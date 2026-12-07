# Prototipo React de NuLen - Texas 2

Proyecto Next.js de la carpeta de diseño del Drive, guardado como referencia visual para el rediseño de TX2. Las pantallas usan datos de ejemplo y una ilustración de cámara cuando falta una URL.

| Referencia | Archivos |
| --- | --- |
| Distribución de Online e History | [nulen-app.tsx](components/nulen/nulen-app.tsx), [tabs.tsx](components/nulen/tabs.tsx) y [header.tsx](components/nulen/header.tsx) |
| Cámara y tabla de Online | [camera-view.tsx](components/nulen/camera-view.tsx), [measurement-panel.tsx](components/nulen/measurement-panel.tsx) y [pieces-table.tsx](components/nulen/pieces-table.tsx) |
| Listado y detalle de History | [history-view.tsx](components/nulen/history-view.tsx), [history-table.tsx](components/nulen/history-table.tsx) y [history-filters.tsx](components/nulen/history-filters.tsx) |
| Tipografía, colores y estados | [globals.css](app/globals.css), [status-badge.tsx](components/nulen/status-badge.tsx) y [tolerance-bar.tsx](components/nulen/tolerance-bar.tsx) |

Para la app TX2, empieza con el [encargo visual](../../TX2_UI_REDESIGN_HANDOFF.md) y el [contrato de datos y sincronización](../../TX2_UI_DATA_SYNC_CONTRACT.md). Usa este proyecto para consultar la composición y los estilos. El reproductor, el reloj de cámara, el timeline del PLC y las API de TX2 son la fuente para la implementación. Los datos de ejemplo, las reglas comerciales y los transportes de este prototipo son propios del demo.

Si necesitas abrir el demo, usa Node.js y la versión de pnpm indicada en [package.json](package.json). Ejecuta los comandos dentro de esta carpeta en una copia de desarrollo.

```powershell
pnpm install --frozen-lockfile
pnpm dev --hostname 127.0.0.1
```
