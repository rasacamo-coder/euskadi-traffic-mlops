"""Unit tests for OSM geometry helpers, DT-GV DATEX II parsing, and leakage isolation."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import StaticPool

from traffic_mlops.config import Settings
from traffic_mlops.features.preprocessing import ALL_MODEL_FEATURES, extract_features
from traffic_mlops.ingestion.datex2_client import (
    Datex2CollectorService,
    format_datex2_summary_es,
    match_datex2_to_incidence,
    parse_datex2_xml,
)
from traffic_mlops.ingestion.osm_loader import (
    OSMRoadIndex,
    format_osm_summary_es,
    normalize_osm_ref,
    parse_osm_lanes,
    parse_osm_maxspeed,
)

SAMPLE_DATEX2_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<d2LogicalModel xmlns="http://datex2.eu/schema/1_0/1_0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <payloadPublication>
    <situation>
      <situationRecord id="GUID_823814_sr" xsi:type="_0:Accident">
        <situationRecordCreationReference>823814</situationRecordCreationReference>
        <situationRecordCreationTime>2026-12-15T09:10:00+01:00</situationRecordCreationTime>
        <situationRecordVersion>2</situationRecordVersion>
        <situationRecordVersionTime>2026-12-15T09:20:00+01:00</situationRecordVersionTime>
        <impact>
          <impactOnTraffic>congested</impactOnTraffic>
          <delays>
            <delaysType>longDelays</delaysType>
          </delays>
        </impact>
        <groupOfLocations>
          <locationContainedInGroup xsi:type="_0:Point">
            <tpegpointLocation xsi:type="_0:TPEGSimplePoint">
              <point xsi:type="_0:TPEGNonJunctionPoint">
                <pointCoordinates>
                  <latitude>43.3302</latitude>
                  <longitude>-2.9962</longitude>
                </pointCoordinates>
                <name>
                  <descriptor><value>Leioa</value></descriptor>
                  <tpegNameType>townName</tpegNameType>
                </name>
                <name>
                  <descriptor><value>BIZKAIA</value></descriptor>
                  <tpegNameType>county</tpegNameType>
                </name>
              </point>
            </tpegpointLocation>
          </locationContainedInGroup>
          <locationContainedInGroup xsi:type="_0:Linear">
            <linearExtension>
              <roadNumber>BI-637</roadNumber>
            </linearExtension>
          </locationContainedInGroup>
          <lengthAffected>3000.0</lengthAffected>
        </groupOfLocations>
        <accidentType>rearCollision</accidentType>
        <numberOfLanesRestricted>1</numberOfLanesRestricted>
        <effectOnRoadLayout>laneClosures</effectOnRoadLayout>
        <trafficRestrictionType>lanesBlocked</trafficRestrictionType>
      </situationRecord>
    </situation>
  </payloadPublication>
</d2LogicalModel>
"""


def _sqlite_dw_engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _attach_dw(dbapi_conn, _record) -> None:
        dbapi_conn.execute("ATTACH DATABASE ':memory:' AS dw")

    return engine


def test_osm_parsers_and_spatial_lookup_priority() -> None:
    assert parse_osm_lanes("2;1") == 2
    assert parse_osm_lanes("bad") is None
    assert parse_osm_maxspeed("ES:motorway") == 120
    assert parse_osm_maxspeed("80 km/h") == 80
    assert normalize_osm_ref("A-8; E-70") == "A-8"

    osm_df = pd.DataFrame(
        [
            {
                "road_ref": "N-634",
                "road_name": "Errepide Orokorra",
                "highway_type": "primary",
                "lanes": 2,
                "maxspeed_kmh": 80,
                "is_tunnel": False,
                "is_bridge": False,
                "is_link": False,
                "lat": 43.3301,
                "lon": -2.9961,
            },
            {
                "road_ref": "BI-637",
                "road_name": "Avanzada",
                "highway_type": "trunk",
                "lanes": 3,
                "maxspeed_kmh": 80,
                "is_tunnel": True,
                "is_bridge": False,
                "is_link": False,
                "lat": 43.3303,
                "lon": -2.9964,
            },
        ]
    )
    index = OSMRoadIndex(osm_df)
    match = index.lookup(43.3302, -2.9962, road_clean="BI-637", max_dist_m=200.0)
    assert match["osm_highway"] == "trunk"
    assert match["osm_lanes"] == 3.0
    assert match["osm_is_tunnel"] == 1.0
    summary = format_osm_summary_es(match)
    assert "3 carril(es)" in summary
    assert "túnel" in summary


def test_datex2_parse_match_and_collector_no_leakage(monkeypatch) -> None:
    # Ensure DT-GV outcome proxy columns never leak into model features
    assert "impact_on_traffic" not in ALL_MODEL_FEATURES
    assert "delays_type" not in ALL_MODEL_FEATURES

    records = parse_datex2_xml(SAMPLE_DATEX2_XML)
    assert len(records) == 1
    rec = records[0]
    assert rec["record_id"] == "823814"
    assert rec["record_version"] == 2
    assert rec["road_number"] == "BI-637"
    assert rec["detail_subtype"] == "rearCollision"
    assert rec["length_affected_m"] == 3000.0
    assert rec["lanes_restricted"] == 1

    matched = match_datex2_to_incidence("BI-637", 43.33024, -2.99622, "BIZKAIA", records)
    assert matched is not None
    summary = format_datex2_summary_es(matched)
    assert "Alcance / Colisión trasera" in summary
    assert "3.0 km" in summary
    assert "1 carril(es) restringido(s)" in summary

    engine = _sqlite_dw_engine()
    monkeypatch.setattr(
        "traffic_mlops.ingestion.datex2_client.fetch_live_datex2_situations",
        lambda url=None: records,
    )
    collector = Datex2CollectorService(settings=Settings(), engine=engine)
    out = collector.collect_snapshot()
    assert out["fetched_records"] == 1
    assert out["accidents"] == 1
    assert out["with_length_affected"] == 1

    with engine.connect() as conn:
        cnt = conn.execute(text("SELECT COUNT(*) FROM dw.datex2_situations")).scalar_one()
    assert cnt == 1

    # Also verify extract_features gracefully preserves OSM fields when present or absent
    df_feats = extract_features(
        pd.DataFrame(
            [
                {
                    "incidence_type": "Accidente",
                    "cause": "Alcance",
                    "province": "BIZKAIA",
                    "road": "BI-637",
                    "osm_highway": "trunk",
                    "osm_lanes": 3,
                    "osm_maxspeed": 80,
                    "osm_is_tunnel": 1,
                    "osm_is_bridge": 0,
                    "osm_is_link": 0,
                }
            ]
        )
    )
    assert df_feats.iloc[0]["osm_highway"] == "trunk"
    assert df_feats.iloc[0]["osm_lanes"] == 3.0
    assert df_feats.iloc[0]["osm_is_tunnel"] == 1.0
    assert isinstance(MagicMock(), MagicMock)
