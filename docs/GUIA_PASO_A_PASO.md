# Guía Paso a Paso: Euskadi Traffic MLOps

Esta guía explica todo el proyecto de forma directa, en lenguaje claro y sin tecnicismos innecesarios, para que puedas recorrerlo, entenderlo y explicarlo con seguridad de principio a fin.

---

## 1. El proyecto en 1 minuto

Cuando ocurre un incidente en las carreteras del País Vasco (un accidente, una avería o lluvia intensa), los primeros avisos suelen publicarse con pocos detalles: sabemos qué tipo de incidente es, en qué carretera ocurrió y a qué hora, pero **muchas veces todavía no viene informado qué tan grave es**.

**Qué hace esta plataforma:**
1. **Recoge automáticamente cada día** los avisos reales de tráfico publicados por el Gobierno Vasco (**Open Data Euskadi**) y los cruza con el **tiempo meteorológico por hora** de cada provincia (**Open-Meteo**).
2. **Entrena un modelo predictivo** que estima la probabilidad de que cada incidencia sea **BAJA** (fluido), **MEDIA** (retención puntual) o **ALTA** (corte grave).
3. **Muestra las predicciones en un mapa limpio** y las combina con **ojos en vivo**: al hacer clic sobre cualquier incidente, consulta un servicio aparte con **YOLOv8n** y las **248 cámaras activas de Euskadi** para ver en directo cuántos vehículos hay en la zona.
4. **Vigila en todo momento** si los datos nuevos han cambiado respecto al entrenamiento (**Evidently + Grafana**) y valida automáticamente el código antes de publicarlo (**GitHub Actions**).

---

## 2. Mapa de piezas en palabras sencillas

Piensa en la plataforma como en una redacción de tráfico donde cada programa hace un único trabajo bien separado:

```mermaid
flowchart LR
    A["Open Data Euskadi + Open-Meteo\n(Datos reales de tráfico y clima)"] --> B["Airflow\n(El reloj automático)"]
    B --> C["MinIO\n(Archivo histórico en crudo)"]
    B --> D["PostgreSQL\n(Base de datos ordenada)"]
    D --> E["MLflow\n(Laboratorio y registro del mejor modelo)"]
    E --> F["FastAPI Core (:8000)\n(Motor de predicciones)"]
    G["Vision API YOLO (:8001)\n(Lector de 248 cámaras en directo)"] --> H["Streamlit (:8501)\n(La web que ves y usas)"]
    F <--> H
    D --> I["Evidently + Grafana (:3000)\n(Vigilancia de cambios y latencia)"]
    I --> H
```

| Pieza | En una frase sencilla | Puerto |
| :--- | :--- | :---: |
| **Apache Airflow** | El «jefe de turnos» automático: descarga datos diarios, entrena modelos y revisa si hay cambios. | `8080` |
| **MinIO** | El archivo histórico en disco (como un Google Drive interno): guarda JSON crudos, modelos y reportes HTML. | `9001` |
| **PostgreSQL** | La base de datos ordenada donde cada aviso de tráfico, observación de clima y predicción tiene su fila. | `5432` |
| **MLflow** | El cuaderno de notas del laboratorio: compara modelos, guarda métricas y marca cuál es el `@champion` en activo. | `5000` |
| **FastAPI Core** | El cerebro rápido que responde en milisegundos cuando la web pide predecir una incidencia. | `8000` |
| **Vision API (YOLOv8n)** | Un servicio separado que busca la cámara pública más cercana y cuenta coches, motos y camiones en la foto actual. | `8001` |
| **Evidently y Grafana** | Los sensores de vigilancia: miden si el tráfico de hoy se parece al de entrenamiento y lo pintan en gráficas. | `3000` |
| **Streamlit** | La aplicación web amigable que junta mapa, simulador, cámaras y gráficas en un solo sitio. | `8501` |

---

## 3. El viaje del dato paso a paso (con capturas reales)

### Paso 0: La puerta de entrada en la web (`Inicio`)

Al abrir **http://localhost:8501** verás un menú ordenado a la izquierda con cuatro pantallas (**Inicio**, **Mapa en vivo**, **Simulador**, **Monitorizacion MLOps**), el estado en vivo de las dos APIs y los accesos directos a todas las herramientas internas.

![Pantalla de Inicio en Streamlit](screenshots/01_streamlit_inicio.png)

La pantalla **Inicio** muestra de un vistazo cuántos datos reales hay guardados en tu base de datos (`131.097` incidencias históricas, `79.056` registros horarios de clima y `6.144` predicciones servidas), el flujo completo en 4 pasos y las reglas de severidad oficiales de Trafikoa / DGT.

---

### Paso 1: Ingesta diaria y automática (`Apache Airflow` → `MinIO` + `PostgreSQL`)

Cada día se ejecuta el flujo `01_ingest_traffic_euskadi` en **Airflow**. Su trabajo es:
1. Consultar la API de Open Data Euskadi y guardar una copia intacta en **MinIO** por si algún día hiciera falta reprocesar el historial.
2. Limpiar coordenadas, nombres de carreteras y niveles oficiales, y guardarlos en PostgreSQL (`dw.traffic_incidences`) usando un mecanismo llamado **`UPSERT`**:
   - **Si la incidencia es nueva** (`incidence_id` nunca visto): crea una fila nueva.
   - **Si la incidencia ya existía** (por ejemplo, llegó sin nivel oficial y horas después el operador la marcó como `Amarillo`): actualiza esa misma fila sin crear duplicados.
3. Descargar el clima horario de las 3 provincias desde Open-Meteo (`dw.weather_observations`).

![DAGs de Apache Airflow](screenshots/05_airflow_dags.png)

En Airflow (`http://localhost:8080`) solo hay **3 flujos claros**: ingesta (`01`), entrenamiento (`02`) y vigilancia de drift (`03`).

---

### Paso 2: Entrenamiento, comparación justa y selección del mejor modelo (`MLflow`)

Cuando corre el flujo `02_train_and_register_model`, el sistema carga las incidencias limpias ya cruzadas con su clima de esa misma hora (excluyendo avisos rutinarios de puertos de montaña para que no distorsionen el aprendizaje).

Después entrena tres algoritmos (`LogisticRegression`, `RandomForest` y `HistGradientBoosting`), valida en orden cronológico real (*Walk-Forward CV*, sin mezclar futuro con pasado) y aplica **3 reglas automáticas de seguridad**:
1. Ningún modelo entra si no supera un suelo mínimo de calidad (`F1-macro >= 0.45`).
2. Si ya hay días posteriores nuevos sin tocar, enfrenta al campeón actual contra el aspirante sobre exactamente esos mismos días futuros.
3. Si se reentrena el mismo día sin datos futuros nuevos, compara su validación cruzada (`cv_f1_macro_mean`).

Solo si gana de forma limpia recibe la etiqueta **`@champion`** en **MLflow**, como ves en el experimento `euskadi-traffic-severity`:

![Experimentos y modelos en MLflow](screenshots/06_mlflow_experiments.png)

---

### Paso 3: Predicción en directo y ojos sobre el terreno (`FastAPI` + `Vision API` + `Mapa en vivo`)

Esta es la parte visible del día a día en **Mapa en vivo**:

![Mapa en vivo con incidencias y camaras YOLO](screenshots/02_streamlit_mapa_yolo.png)

Fíjate en cómo trabajan juntas las dos APIs sin estorbarse:
1. La web descarga las incidencias de hoy y se las envía en lote al servicio principal **FastAPI Core (`:8000`)**.
   - El selector **`Alcance`** arranca fijado en **Imprevistos reales (`Accidente / Seguridad vial / Meteorologia`)** para ocultar el ruido de obras programadas o puertos abiertos (puedes cambiarlo si quieres revisarlos).
2. Al hacer clic en cualquier incidencia (o en cualquier punto negro de cámara), aparece el **Inspector** a la derecha con:
   - Qué predijo el modelo y cuánto repartió entre `BAJA`, `MEDIA` y `ALTA`.
   - Una llamada bajo demanda al microservicio independiente **Vision API (`:8001`)**, que busca entre las **248 cámaras verificadas** (`157` en Bizkaia, `52` en Araba y `39` en Gipuzkoa) la más cercana con imagen activa y ejecuta **YOLOv8n** con doble pasada (imagen completa + enfoque automático sobre el 72 % inferior de la calzada).
   - A la derecha ves siempre lado a lado la **Foto original** y las **Detecciones YOLOv8n** (en la captura superior, sobre la incidencia real en la `A-8 · Basauri`, la cámara `DOMO - AP-8 Basauri` a `0,24 km` confirma `Moderado (9 vehículos): 8 coches y 1 pesado`).

Si quieres probar escenarios hipotéticos cambiando provincia, hora, lluvia o viento manualmente, dispones también de la pantalla **Simulador**:

![Simulador de escenarios en Streamlit](screenshots/03_streamlit_simulador.png)

Y por debajo, ambas APIs tienen su propia documentación interactiva lista para probar con un clic:

![FastAPI Core Swagger](screenshots/07_fastapi_swagger.png)

![Vision API Swagger](screenshots/08_vision_api_swagger.png)

---

### Paso 4: Vigilancia de cambios y salud (`Evidently` + `Grafana`)

Un modelo que funcionaba bien en otoño puede empeorar cuando cambia el clima de invierno o cambian las carreteras con obras. Para eso corre diariamente `03_monitor_data_drift` usando **Evidently**, comparando la distribución de variables actuales frente a la referencia de entrenamiento:

![Monitorizacion MLOps con Grafana embebido](screenshots/04_streamlit_monitoring_grafana.png)

Desde la propia pestaña **Monitorizacion MLOps** ves directamente el panel de **Grafana** (estado de alerta de drift, porcentaje de columnas afectadas, predicciones totales servidas y latencia media de `10,2 ms`) y debajo puedes abrir el reporte HTML completo guardado en MinIO.

---

### Paso 5: Calidad automática en GitHub (`GitHub Actions`)

Cada vez que subes cambios al repositorio:
- `ci.yml` comprueba estilo (`ruff`), ejecuta toda la batería de tests automáticos (`pytest`) y valida que `docker-compose.yml` construye bien todas las imágenes.
- `cd.yml` construye las imágenes de producción en `main` y realiza una prueba de arranque antes de publicarlas.

---

## 4. Cómo arrancarlo, usarlo y enseñarlo en 5 minutos

### Arranque diario (2 pasos)
1. Abre **Docker Desktop** en Windows y espera a que el icono indique que está listo.
2. En PowerShell, dentro de la carpeta del proyecto, ejecuta:
   ```powershell
   docker compose up -d
   ```
3. Abre **http://localhost:8501** en tu navegador.

### Accesos directos
- **Aplicación principal:** http://localhost:8501
- **Airflow (orquestación):** http://localhost:8080 (`admin` / `admin`)
- **MLflow (experimentos):** http://localhost:5000
- **Grafana (paneles completos):** http://localhost:3000/d/euskadi-traffic-mlops
- **MinIO (almacenamiento):** http://localhost:9001 (`minioadmin` / `minioadmin`)
- **FastAPI Core Swagger:** http://localhost:8000/docs
- **Vision API Swagger:** http://localhost:8001/docs

### Guion rápido si quieres enseñarlo en 5 minutos
1. Empieza en **Inicio** explicando qué problema resuelve y señala los contadores reales (`131.097` filas en PostgreSQL, `v13` `@champion`).
2. Pasa a **Mapa en vivo**: enseña los imprevistos reales sin ruido, clica una incidencia con cámara cercana y muestra la foto original junto a las cajas **YOLOv8n** como verificación visual en tiempo real.
3. Abre **Simulador** y lanza un escenario con lluvia o accidente para enseñar la respuesta instantánea y la barra de probabilidades.
4. Termina en **Monitorizacion MLOps** enseñando el panel de **Grafana** integrado con latencia en vivo y el estado de *Data Drift* de **Evidently**, junto con un vistazo rápido a los 3 DAGs en **Airflow** y el experimento en **MLflow**.

---

## 5. Preguntas frecuentes explicadas sin rodeos

### ¿Por qué el porcentaje de confianza cambia en cada predicción si el modelo es el mismo?
Porque la confianza no es la nota global del modelo, sino qué tan claro ve **ese caso concreto**. El modelo reparte el 100 % entre `BAJA`, `MEDIA` y `ALTA`: si una incidencia se parece muchísimo a casos pasados de un solo tipo, sale un porcentaje alto (p. ej. 88 %); si en el histórico casos iguales terminaron unas veces en `BAJA` y otras en `MEDIA`, sale repartido (p. ej. 45 % frente a 40 %), avisándote de que conviene mirar la cámara.

### ¿Por qué en imprevistos reales el acierto ronda el 55–65 % y no el 95 %?
Porque **la API pública no dice cuántos coches chocaron ni cuántos carriles quedaron cortados**. Con solo saber «Accidente en la A-8 a las 08:30 con 10 grados», puede haber sido un pequeño golpe en el arcén (`BAJA`) o una colisión múltiple que corta dos carriles (`MEDIA`/`ALTA`). De hecho, en el experimento con **3 años completos (`2023–2026`, `24.104` imprevistos)** confirmamos que ampliar de 45 días a 3 años mejora notablemente la detección de incidencias graves `ALTA` (de `0 %` a `75,9 %` de recall) y alcanza hasta un `67,5 %` en vías secundarias en riesgo binario, pero demuestra el límite físico de la ficha inicial. Precisamente por ese límite cobra todo el sentido conectar la cámara en directo mediante YOLO.

### ¿Por qué antes una obra en `BI-626 Sondika` daba `100 % ALTA`?
Porque las empresas y diputaciones republicaban casi cada madrugada el mismo corte de obras (`54` veces en `45` días, todas etiquetadas `Negro`), y el modelo memorizaba ese patrón repetido. Al filtrar `Alcance` por **Imprevistos reales** en el mapa y al evaluar aparte en la rama experimental, eliminamos esa falsa sensación de acierto basada en obras fijas.

### ¿Por qué el módulo de cámaras YOLO va aparte en el puerto `8001`?
Por limpieza de ingeniería:
1. No obliga a meter librerías pesadas de visión (`onnxruntime`, `pyproj`, `Pillow`) dentro de Airflow ni del servidor principal de predicción (`:8000`).
2. Las cámaras no tienen histórico de fotos antiguas para entrenar el clasificador tabular; funcionan mucho mejor como **ojos bajo demanda en tiempo real** cuando tú eliges qué incidencia quieres comprobar.
