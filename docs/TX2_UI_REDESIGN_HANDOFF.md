# Encargo de rediseño de NuLen – Texas 2

Este documento guía el trabajo del agente en el servidor TX2. Las referencias de diseño son las dos capturas Vercel de Online e History, las maquetas PAG 1 y PAG 2 y el prototipo Next.js de la carpeta «5. Application CODE». El [prototipo React en Next.js](tx2-ui-references/react/README.md) acompaña a las capturas de ambas vistas.

Base revisada en `main` · `50c483066fb874c58caa80597baf541a5760444a`. Antes de implementar, comprueba qué commit corre en el servidor y coteja sus rutas y puntos de integración con el [contrato de datos y sincronización](TX2_UI_DATA_SYNC_CONTRACT.md).

## Aspecto común

- Usa un encabezado azul marino, con la identificación de la estación a la izquierda, «NuLen – Texas 2» al centro y el estado de conexión a la derecha. Debajo, coloca la navegación Online e History. Conserva los enlaces reales `/` y `/history`.
- Usa fondo gris claro `#f1f3f6`, tarjetas blancas, bordes `#e2e6ec`, encabezado `#111827`, texto `#0f172a` y fondo de video `#0b1220`. Usa cifras tabulares o monoespaciadas para mediciones y horas.
- Presenta estados con texto y color. El verde `#15803d` sirve para «Valid», el ámbar `#a16207` para «Review» y el rojo `#c62828` para fallos reales. La señal del PLC y el estado de conexión merecen etiquetas propias.
- En escritorio usa las dos columnas de la referencia para Online y una tabla de ancho completo para History. En pantallas estrechas, apila las tarjetas y permite desplazamiento horizontal dentro de la tabla cuando haga falta.

## Online · ruta `/`

![Vista Online con la cámara y las mediciones del corte](tx2-ui-references/online.png)

| Zona | Presentación | Datos |
| --- | --- | --- |
| Izquierda · Cutting station | Tarjeta de cámara de solo lectura, video completo, sin recorte ni deformación. Deja visibles el estado de conexión y el perímetro de medición existente. | El mismo reproductor `#live-video` dentro de `#original-stage` con el estado `#live-video-state`. |
| Derecha · Current measurement | Encabezado con la hora del evento y resumen de piezas detectadas y válidas. Tabla densa con una fila por pieza, longitud y estado. El diagrama existente puede acompañar la tabla. | En modo de tiempo fuente, alimenta el panel desde el mismo evento y revisión que consume el diagrama. Usa las piezas y el resumen de esa revisión. |
| Espera y caída de señal | Muestra el estado correspondiente mientras conecta, mide, pierde conexión o carece de medición. | Estados existentes del reproductor, PLC y timeline. Un evento nuevo pendiente o rechazado nunca hereda las piezas del corte anterior. |

Coloca el resumen y la tabla en el punto que ya actualiza el resultado visible. Los rótulos y estilos pueden derivarse de las maquetas. La ilustración animada de barras del prototipo es un recurso del demo. Usa el video que entrega TX2 y conserva la proporción y el área de medición visibles.

## History · rutas `/history` y `/history/<id>`

![Vista History con filtros, tabla de cortes y desglose por pieza](tx2-ui-references/history.png)

- Presenta «All cuts» con una fila por evento guardado. La fila muestra hora del PLC, conteo de piezas detectadas y válidas y estado existente del evento. El resumen superior puede mostrar eventos cargados y conteos que se puedan calcular a partir de esas filas. Identifica el alcance del resumen.
- Al abrir una fila, muestra su detalle con piezas, evidencia canónica, estado de sincronización y correcciones del operador. Una región expandible o un panel de detalle contiguo son compatibles con la referencia. El enlace directo por ID sigue abriendo ese evento aunque quede fuera de la primera página.
- Mantén «Load older events» y el cursor de la API. Si incorporas búsqueda o filtros de presentación sobre los campos disponibles, indica que se aplican a los eventos cargados. Muestra el reproductor histórico y el enlace al clip raw cuando el evento incluya sus URLs. Los eventos que solo tienen imagen deben poder revisarse y corregirse.
- La maqueta incluye orden, colada, producto, turno, objetivo, diferencia contra objetivo, banda de tolerancia, resultado comercial y exportación. Incorpora esos elementos solo cuando exista una fuente real y acordada para cada campo o función. La API revisada no ofrece ese conjunto de datos. Para esta entrega visual usa los campos existentes y omite los controles sin datos.
- Conserva la diferencia de corrección del operador con su significado actual, operador menos automático. Esa diferencia y el desfase cámara–PLC representan magnitudes diferentes del «gap vs target» del demo. Las reglas de tolerancia comercial del prototipo se quedan en la referencia visual.

## Orden de implementación

1. Aplica la jerarquía visual en [templates/live.html](../templates/live.html), [templates/history.html](../templates/history.html), [static/css/live.css](../static/css/live.css) y [static/css/history.css](../static/css/history.css).
2. Si necesitas código para pintar las tablas, trabaja en las funciones de presentación de [static/js/live.js](../static/js/live.js) y [static/js/history.js](../static/js/history.js). Mantén los puntos de entrada, IDs y contratos descritos en el documento de sincronización. Conserva los controles de corrección y el escapado de valores de la API.
3. Revisa Online e History con los casos de aceptación del documento de sincronización. Entrega la implementación visual como un cambio separado y reporta el commit base, los eventos revisados y las verificaciones realizadas.
