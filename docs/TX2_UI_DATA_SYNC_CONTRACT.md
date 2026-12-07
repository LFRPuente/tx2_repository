# Contrato de datos y sincronización para el rediseño TX2

Este documento acompaña al [encargo visual](TX2_UI_REDESIGN_HANDOFF.md). Describe la versión de referencia en `main` (`50c4830`) y fija las comprobaciones que debe cumplir la implementación visual.

## Un evento, un frame de medición

1. El flanco de medición se identifica por el evento OPC UA y su `SourceTimestamp`. El servidor selecciona el frame de cámara a partir de ese tiempo fuente, valida su desfase y conserva el PTS nativo y la sesión del frame elegido. Si falla la validación, se conserva el resultado de rechazo de sincronización. El lanzador de producción usa cámara y PLC sin el desplazamiento manual de dos segundos de la rama antigua.
2. El backend calcula la medición y la evidencia guardada sobre ese mismo frame. Usa los identificadores y las unidades de la API. `measurement_frame_offset_ms` mide la diferencia cámara–PLC y `plc_delivery_latency_ms` mide por separado la entrega del PLC.
3. Online reproduce video continuo. El reloj de video traduce el PTS que el navegador presentó a tiempo de cámara y cruza ese tiempo con el timeline incremental de eventos. En modo de tiempo fuente, el perímetro verde solo se activa al presentar el frame seleccionado. Si el navegador lo salta, cuenta el salto y deja el video sin esa marca. El resultado puede llegar después en una revisión del mismo evento.
4. History muestra la imagen canónica y las piezas guardadas por ID de evento. La preview en vivo, el JPEG de medición por clave y la imagen histórica tienen propósitos diferentes. La preview del momento no sirve como evidencia de otro frame.

## Puntos de integración de Online

| Función | Contrato que usa la app |
| --- | --- |
| Video y ciclo de vida | Conserva `#live-video`, `#original-stage`, `#live-video-state` y el orden de carga de scripts de [templates/live.html](../templates/live.html). Mantén `autoplay`, `muted` y `playsinline`, la misma instancia de video y el comportamiento de transporte, reconexión y limpieza. |
| Transporte | Reutiliza el inicio, negociación, stream, recuperación, heartbeat y liberación existentes de [static/js/live.js](../static/js/live.js). Las rutas incluyen `/api/live/presentation/config`, `/api/live/stream.mp4`, `/api/live/heartbeat` y `/api/live/disconnect`. Conserva el cliente WebRTC y los modos alternos existentes según el estado del servidor. |
| Estado | `GET /api/live/status?summary=1` y las actualizaciones existentes del PLC alimentan `#top-state`, `#plc-signal` y `#plc-signal-text`. Mantén la diferencia entre conexión, simulación, espera, fallo y medición confirmada. |
| Timeline | `GET /api/live/frame?metadata=1&timeline_after=…&timeline_session=…`, con `timeline_only=1` en el modo sincronizado. Conserva el cursor, la sesión, la recepción de revisiones y el control de solicitudes simultáneas. El timeline identifica el evento con `event_key` y `version`. |
| Panel y perímetro | En el modo sincronizado, `updateMeasurementHighlight()` usa `requestVideoFrameCallback` y [static/js/video_source_clock.js](../static/js/video_source_clock.js) para elegir el evento visible y aplicar `measurement-taken`. Pinta la tabla con el mismo `event.result` que recibe `updateDiagram` en la misma rama; incluye el estado de espera o falta de resultado. Si mantienes el diagrama, conserva sus IDs actuales. Mantén el camino de actualización existente para modos alternos. |
| Longitud y piezas | `result.pieces[]` expone `piece_id`, `measurement.measurement_in` y `valid`. Usa el formateo actual en pies, pulgadas y fracciones de 1/16. Conserva los valores ausentes como tales. El resumen se toma de ese mismo `result.measurement_summary`. |
| Imágenes | `/api/live/image.jpg` muestra una preview y expone `X-Frame-Index`. `/api/live/measurement.jpg?event_key=…` devuelve el JPEG de medición para la clave solicitada cuando está disponible. Conserva el video continuo como fondo de Online. |

El borde verde debe seguir condicionado al frame presentado. Conserva el comportamiento existente de buffer, sesión, relojes y ajuste de latencia. Una respuesta HTTP, el reloj del navegador o un nuevo resultado en la base de datos no autorizan adelantar la tabla ni encender el perímetro. Evita reiniciar o volver a montar el reproductor al pintar una nueva medición.

## Puntos de integración de History

| Función | Contrato que usa la app |
| --- | --- |
| Listado | `GET /api/history/events?limit=100`, con `before_id` al solicitar eventos anteriores. Usa `id` como clave de fila y la hora `plc_source_timestamp`, con el respaldo existente a `app_received_at` o `created_at`. Conserva resultados cargados, IDs estables y enlace directo. |
| Detalle | `GET /api/history/events/<id>` entrega las piezas, `measurement_sync`, `snapshots` y los enlaces disponibles. Usa `snapshots[].original_overlay_url` como evidencia y `video_url` o `raw_video_url` solo si están presentes. Conserva la presentación de falta de video, evidencia o sincronización verificada. Un detalle que llegue tarde debe vincularse a su fila original. |
| Piezas | Conserva `piece_number`, automático, operador, efectivo, confianza, estado, revisión y auditoría. Mantén el significado de `review_required` e `is_valid` y los valores ausentes como tales. |
| Edición y borrado | `PATCH /api/history/events/<id>/pieces/<piece_id>/operator-measurement`. Conserva `expected_revision`, `operator_id`, `reason`, la edición en pies, pulgadas y dieciseisavos o el campo `clear`, los mensajes del servidor y el manejo de `409`. Recarga el mismo evento después de guardar. En simulación las correcciones siguen deshabilitadas. |

En esta entrega las fuentes de datos siguen siendo las rutas Flask de [live_mvp_app.py](../live_mvp_app.py). El rediseño trabaja sobre la presentación. Respeta las reglas existentes de cámara, PLC, inferencia, homografía, calibración, tolerancia temporal, persistencia, retención y despliegue.

## Aceptación en el servidor

| Caso | Evidencia esperada |
| --- | --- |
| Inicio y reconexión de Online | Video continuo con el mismo transporte y estado real. Sin solicitudes duplicadas ni regresión visible de fluidez o latencia en una comparación con la misma fuente y navegador. |
| Un corte normal y dos consecutivos | Compara `event_key`, índice o PTS del frame, hora fuente y piezas contra el detalle guardado. La tabla no adelanta al video ni mezcla nombre, conteos o filas de dos eventos. El perímetro empieza en el frame seleccionado. |
| Frame saltado, reloj sin validar o medición rechazada | No se presenta un verde sustituto. Un resultado tardío solo actualiza su evento cuando corresponde. Los estados de espera y falta de resultado aparecen con texto y la cámara sigue reproduciendo. |
| Histórico reciente y antiguo | Abre un evento por URL directa, carga más resultados y alterna rápidamente entre filas. Verifica que evidencia y piezas coincidan con el ID consultado. Cubre un evento de solo imagen y uno con video, si existe. |
| Corrección del operador | En una copia de pruebas, guarda y borra una corrección y comprueba un conflicto de revisión. La medida automática y la evidencia histórica se conservan; cambian el valor efectivo y la auditoría según la operación. |

Ejecuta `python -m unittest discover -s tests -v` desde el checkout de validación y revisa en particular `test_live_source_clock_js.py` (requiere Playwright para Python y Microsoft Edge), `test_camera_source_sync.py`, `test_live_video_timing.py`, `test_source_timed_live.py`, `test_history_api.py` y `test_sqlite_database.py`. Usa una base de prueba para cambios de corrección y observa cortes normales para la verificación física.
