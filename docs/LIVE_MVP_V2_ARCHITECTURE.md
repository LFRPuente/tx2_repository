# Live MVP V2: arquitectura y auditoria de rendimiento

Fecha: 2026-11-30, America/Chicago.
Estado: propuesta de arquitectura. No desplegada. La auditoria no cambia el
modelo, la resolucion, la calibracion, los datos ni los servicios de produccion.

## Revision del MVP actual

Se implementaron y desplegaron cuatro correcciones previas a la separacion V2:
el reconciliador ya no borra filas por falta de sidecars; la retencion explicita
preserva evidencia ilegible y puede recuperar una expiracion interrumpida.
Los cortes nuevos usan una clave estable de nodo/flanco/SourceTimestamp y no
reescriben los IDs historicos. Los campos del desfase usan la misma diferencia
camara-OPC y reportan la entrega por separado. La seleccion utiliza la sesion y
generacion actuales; conserva el GOP para validar el PTS exacto en un fallo de
cache, sin pintar un frame distinto en Live. El launcher ahora permite 90
entradas comprimidas; no amplian la tolerancia ni retrasan la reproduccion.

Validacion del 30 de noviembre de 2026, 17:37-17:41 America/Chicago:

- De siete flancos nuevos, cinco completaron la captura con offsets de
  -71.687 a -1.982 ms. Uno se rechazo por 254 ms de entrega OPC y otro porque
  el frame previo estaba a -374.7 ms. En este ultimo, el buffer muestra un
  salto de 600 ms en el PTS nativo entre dos paquetes consecutivos ingresados;
  no se encontro un frame que cumpliera 100 ms. No se aislo el origen del hueco.
- La primera prueba Edge en el servidor dio 8.30 FPS presentados, mediana
  de edad 2.77 s, maximo 8.68 s y ningun verde real observado. El guard del
  indicador paso con casos sinteticos en el navegador.
- Luego se agruparon los recortes del buffer MSE y se evitaron escrituras DOM
  y llamadas a play repetidas. La segunda prueba dio 8.82 FPS, mediana de
  edad 2.67 s y pausa maxima de 3.675 s. No hubo retrocesos de tiempo fuente
  ni cortes nuevos durante esa segunda prueba. No cumple fluidez; la prueba
  no fue en la consola fisica.
- Reportes locales: `outputs/diagnostics/live_mp4_20261130_233839.json`,
  `outputs/diagnostics/live_mp4_20261130_234114.json` y el respaldo SQLite
  `outputs/diagnostics/live_sync_release_20261130_233647Z`.

Las cifras de la seccion de hallazgos son la linea base anterior. La
implementacion de los procesos V2 sigue pendiente.

### Pruebas aisladas, 17:44-17:50 America/Chicago

Se midieron las etapas de manera secuencial, sin reiniciar el servicio ni
escribir al PLC o a History. Cada muestra es corta y las condiciones no son
un A/B simultaneo de la misma carga.

| Etapa | Resultado | Reporte bajo `outputs/diagnostics/` |
| --- | --- | --- |
| RTSP directo, sin decodificar | 29.93 FPS, 630/630 timestamps validos, hueco maximo de PTS de 50 ms; pausa de llegada de hasta 126 ms. | `stage_rtsp_20261130_234455.json` |
| OPC, solo lectura | 108/108 lecturas Good, ida y vuelta p50 31 ms y p95 256 ms. Sin flancos en la muestra; no mide entrega de cortes. | `stage_opc_20261130_234528.json` |
| NVDEC/NVENC/mux, archivo local | 30.07 FPS; 9.34 ms p50, 16.93 ms p95 del pipeline; 2 de 285 frames por encima de 33.3 ms. | `stage_gpu_20261130_234847.json` |
| Salida HTTP, sin reproductor de prueba | 30.01 fragmentos/s, 206 ms de edad p50, pausa de llegada de hasta 147 ms; sin reinicios. | `stage_http_20261130_234602.json` |
| Edge, MP4 local | 29.74 FPS. Con MSE precargado: 29.87 FPS, 1 frame descartado y decodificacion por software. | `stage_mse_prebuffered_20261130_234806.json` |
| Edge, MSE con entrega local a ritmo real | 28.71 FPS, 291/291 timestamps mapeados y 1.1 ms p95 para append. | `stage_mse_paced_20261130_234940.json` |
| Produccion, observacion con un espectador | Promedio de 30.10 FPS de camara y 29.81 codificados, pero encode reporto una llamada de 1963.9 ms, edad de 2356 ms y una ventana con hueco de PTS de 967 ms. | `stage_production_passive_20261130_235017.json` |

Cada etapa de video mostro capacidad para acercarse a 30 FPS en la muestra aislada.
El problema observable es intermitente en la ruta integrada y ya aparece antes
del navegador. El tiempo de encode es tiempo de pared; no prueba saturacion de
la GPU ni establece que el bloqueo cause el hueco RTSP. El siguiente diagnostico
debe registrar demux, espera de cola, NVDEC, NVENC y publicacion sobre la misma
linea de tiempo de produccion. En cinco mediciones recientes, YOLO/reglas
tomaron 11-22 ms frente a 39-54 ms de overlay; son costes por corte, no por frame.

### Localizacion de las pausas, 17:52-17:57 America/Chicago

- **Entrada.** En el mismo intervalo, un lector RTSP independiente obtuvo
  782 paquetes, 30.10 FPS y un hueco maximo de PTS de 50.01 ms. El buffer de
  produccion registro hasta 1083.33 ms en paralelo, con el mismo perfil de
  captura. Dos rechazos confirmaron huecos en el PTS nativo de 366.67 y
  600.01 ms entre entradas consecutivas de la misma sesion. La evidencia
  apunta a la sesion o al lector de produccion, no a un paro global de la
  camara. No distingue aun perdida/omision en el transporte de descarte
  previo al buffer en el lector.
- **NVDEC, NVENC y CPU.** Durante 75 s pasivos, NVDEC alcanzo 220.63 ms y
  NVENC 1065.11 ms de tiempo de pared; empaquetado hasta 6.35 ms. La GPU
  reporto como maximos muestreados 9% de encoder y 11% de decoder. En un
  episodio con ambos vCPU al 100%, `Code.exe` represento aproximadamente
  86% de la capacidad de la VM y la salida tenia 3.48 s de edad. Hubo otro
  episodio con 2.86 s de edad y cero espectadores. Son indicios fuertes
  de contencion de CPU, no una prueba de que todos los bloqueos de NVENC
  vengan de un solo proceso. El encoder corre aun sin espectadores.
- **Web y navegador.** El estado tuvo un p95 de 405 ms durante la ventana
  degradada; la cola de espectadores registro tres desconexiones. El Edge
  aislado y la salida HTTP habian pasado cerca de 30 FPS, por lo que no
  explican por si solos un hueco en la entrada. No se estrese Waitress ni
  se abrieron espectadores adicionales en la observacion pasiva.
- **Vision y PLC.** En 27 cortes guardados, la mediana desde recepcion de
  imagen a resultado fue 176.19 ms. De la vision, YOLO/reglas fueron
  17.62 ms, Sobel 8.90 ms, homografia 30.42 ms y overlay 42.09 ms.
  En las 30 entradas observadas hubo dos rechazos de frame y uno de
  entrega OPC. Se vio degradacion sin grabacion activa, asi que la vision
  por evento no explica todos los paros.
- **Persistencia.** History respondio en 20.87 ms de mediana. Recorrer y
  parsear 466 JSON (24.69 MiB) costo 412-443 ms en tres mediciones de solo
  lectura. Es trabajo eliminable, pero no se correlaciono causalmente con
  el bloqueo de 1 s. No se modificaron SQLite, el PLC ni la configuracion.

Siguiente prueba A/B: repetir con el editor abierto y cerrado, sin alterar
el perfil AXIS, con el mismo numero de espectadores. Instrumentar el conteo
de paquetes antes de aplicar filtros, los motivos de descarte y el tiempo
de pared/CPU de las etapas. Priorizar aislamiento de adquisicion/gateway y
evitar codificar sin demanda solo tras verificar el arranque del visor y
el frame exacto de History. Reportes locales `bottleneck_runtime_20261130_235439.json`,
`bottleneck_process_cpu_20261130_235603.json`,
`bottleneck_rtsp_comparison_20261130_235739.json`,
`bottleneck_vision_20261130_235412.json` y
`bottleneck_history_20261130_235641.json`.

### Revision de optimizacion del software, 18:16-18:21 America/Chicago

1. **Acoplamiento de medios.** NVDEC, NVENC y el empaquetado corren en el
   mismo bucle; una espera en `video.encode()` frena el consumo de nuevos
   paquetes. Al regresar, el bucle sigue decodificando el atraso para
   recuperar referencias H.264, aunque ya no publique esos frames. La
   captura va en otro thread: esto explica acumulacion en presentacion,
   no prueba por si solo el origen de un hueco RTSP. Separar etapas con
   limites de cola y recuperar por GOP; nunca eliminar referencias H.264
   arbitrarias ni sustituir la imagen de medicion. Gatear NVENC cuando
   no haya espectadores; mantener la reserva exacta para History.
2. **Prueba de copia directa.** El H.264 High original se empaqueto a
   30.00 FPS, 0.0 ms de error PRFT observado y 1.89 ms p95 de mux. Uso
   52.3 Mbps frente a 12 Mbps configurados de NVENC. Edge por software
   presento solo 18.43 FPS de la copia, frente a 29.82 FPS de NVENC al
   reproducir archivos locales. La copia no reemplaza el perfil actual
   en este servidor sin validar el cliente. Reportes:
   `source_copy_probe_20261201_001646.json` y
   `live_copy_browser_ab_20261201_001809.json`.
3. **Aceleracion del navegador.** Con el mismo archivo NVENC, pasar de 1x
   a 1.25x elevo los descartes de 4 a 26 y el mayor intervalo entre frames
   de 67 a 383 ms en la prueba corta. Evitar aumentar trabajo al intentar
   recuperar atraso: hacer catch-up moderado solo con margen comprobado
   de decodificacion. No retroceder el video ni reasignar el verde.
4. **Costo del frame canonico fuera de cache.** Una conversion desde la
   superficie ya decodificada costo 30.44 ms de mediana. Un nuevo NVDEC
   mas el replay de 15, 30 o 62 paquetes tomo aproximadamente 250-265,
   328-361 o 460-463 ms, respectivamente. El primer arranque fue 512 ms.
   Hace falta contar los misses de produccion; el costo medido no es su
   frecuencia. Reservar el frame exacto en un pool acotado y reutilizar
   el decoder de recuperacion tras medir bajo carga. Reporte:
   `live_gop_cost_20261201_002015.json`.
5. **Resultado y evidencia.** El overlay se construye antes de publicar
   las medidas, incluso si despues se descarta por falta de piezas.
   Dibujar el overlay y luego el perimetro hace dos copias completas de
   BGR. Publicar numeros primero y usar una sola imagen de evidencia al
   guardar, con la misma revision de configuracion y el mismo frame.
6. **Polling y almacenamiento.** Sin cambios, 5.81 KB por respuesta
   incremental (4.03 ms p50); cada espectador repite 10 consultas/s.
   El resultado se compacta otra vez aunque no haya un evento nuevo;
   el status abre SQLite para salud por navegador. Cache por revision
   y estado muestreado, luego push. Los sidecars tienen doble escritura
   y relectura para indexarlos, ademas del scan periodico. Usar datos
   ya parseados y una cola de importacion por cambios, conservando las
   correcciones y la retencion segura. Reporte: `live_metadata_cost_20261201_002039.json`.
7. **Lo que no parece prioritario.** En la prueba aislada, clonar un
   paquete fue 108 us p95, calcular estadisticas del buffer 66 us y
   recuperar un item 7 us. Son optimizaciones secundarias frente a los
   bloqueos de segundos. Reporte: `live_hotpath_microbench_20261201_002058.json`.

No se desplegaron cambios de la app como parte de esta revision.

### Correcciones locales y pruebas

- NVDEC y NVENC ahora usan threads separados, con una sola imagen pendiente
  de presentacion. Un cambio de contexto CUDA o un resultado demasiado viejo
  inicia una nueva sesion MP4, sin mezclar fragmentos. NVENC se activa con
  un visor; al quedar ocioso, el decoder permanece disponible para History.
- La seleccion reserva hasta dos superficies exactas; los demas casos
  conservan replay por PTS. El resultado se publica antes del dibujo;
  la evidencia se dibuja solo para cortes que se van a guardar.
- El cliente limita catch-up a 1.05x si no hay descartes recientes y pide
  solo el timeline. El estado de SQLite se comparte brevemente entre
  navegadores. Se reintentan los sidecars pendientes sin recorrer el archivo
  completo entre eventos; la recuperacion de arranque sigue leyendo el disco.
- Hardware aislado: 420 ms de bloqueo artificial de salida, NVDEC avanzo
  12 frames, la cola no excedio uno y se pudo bajar la imagen de medicion
  de 2880x2160. Se verificaron 66 fragmentos con timestamps crecientes y
  cero produccion NVENC antes de pedir vista y despues de desconectar.
- Edge con Waitress local y el archivo de prueba: 70/70 timestamps
  mapeados, 25.4 FPS en la muestra corta y ningun error JavaScript.
  Reportes `isolated_on_demand_live_20261201_003110.json` e
  `isolated_demand_browser_20261201_003238.json`. No se midieron cortes ni
  fluidez de produccion despues de esta implementacion local.

### Despliegue de las correcciones, 18:35-18:40 America/Chicago

- Respaldo SQLite previo: 494 eventos. La auditoria posterior encontro
  intactas todas sus filas, snapshots, piezas, correcciones y assets. La
  verificacion rapida de SQLite y las huellas de calibracion coincidieron.
- La primera prueba detecto cuatro reinicios de presentacion en 37 s.
  La salida tardia de NVENC reiniciaba al pasar 1 s. Se mantuvo ese
  limite para la cola, pero se conservaron los paquetes ya codificados
  hasta el limite existente del stream de 3 s para no romper referencias
  H.264 ni reconectar por un solo frame moderadamente tardio.
- Con el ajuste activo, 36 s de observacion con cero o un visor dieron
  22.8 FPS de entrada, 18.5 FPS codificados y edad de salida de 674 ms
  p50, 2532 ms maximo. La cola no supero uno y no se reinicio ni decoder
  ni encoder durante la muestra. Siguen apareciendo huecos de entrada
  de hasta 1 s; la fluidez a 30 FPS no esta validada.
- Se comprobaron tres cortes reales en History: los IDs y la hora del
  frame coinciden con el timeline, a -13.689, -16.318 y -27.579 ms de
  la muestra OPC. Dos usaron la cache NVDEC y uno replay exacto del GOP.
  No se probo la aparicion del verde en pantalla durante esos cortes.
- Artefactos: `outputs/diagnostics/on_demand_release_20261201_003538Z`.

### Segunda revision de fluidez, 18:43-18:44 America/Chicago

- Waitress conserva su high-water mark de 16 MiB por conexion, aparte de
  la cola de un frame del encoder y la cola del visor. Un cliente TCP
  local artificial que no leia acumulo 16,779,520 bytes (11.19 s a
  12 Mbps) en Waitress. Con un umbral candidato de 256 KiB, el mismo
  ensayo acumulo 262,180 bytes (0.175 s). Esto demuestra la capacidad
  oculta del buffer HTTP, no que se llenara en la conexion de produccion.
  Medir el transporte real antes de aplicar el limite. Reporte local:
  `outputs/diagnostics/waitress_backpressure_20261201_004304.json`.
- El cliente no comprueba atraso sostenido mientras avanza el video.
  Aun en condiciones ideales, pasar de 2 s de cola al umbral de 0.7 s
  a 1.05x toma unos 26 s. El timeout de 8 s mide falta de progreso,
  no edad del frame. Ajustar con presupuesto de latencia y recuperacion
  hacia adelante por fotograma clave, no reactivar catch-up agresivo.
  El arranque tambien recibe el GOP completo, por lo que puede abrir
  con video antiguo aun si el servidor publica al dia.
- Con indice de captura continuo, el decoder recorre todo el lote
  devuelto por el buffer. El limite de un frame solo se aplica a
  imagenes ya decodificadas. Para recuperar atraso del decoder, saltar
  solo cuando haya un fotograma clave posterior que valga la pena;
  nunca descartar paquetes de referencia o cambiar el frame canonico.
- Una muestra de produccion con 1,784 ms de edad de salida mostro
  1,131 ms de edad de entrada, cola de presentacion vacia y cero frames
  entre captura y entrada del decoder. El transporte al navegador y el
  atraso del decoder no explican esa parte del retraso. El lector solo
  cuenta los paquetes despues de filtrar falta de PTS, espera de
  fotograma clave y desborde de GOP. Registrar entrada anterior a los
  filtros, motivo de descarte y edad de cada etapa para distinguir
  retraso de transporte de captura/demux. Reporte local:
  `outputs/diagnostics/code_review_pipeline_20261201_004439.json`.
- La cota de dos reservas solo limita superficies compartidas, no
  aperturas de NVDEC para replay. Varios cortes juntos pueden hacer
  replay en paralelo. Aislar y acotar ese trabajo por prioridad y medir
  la frecuencia, sin cambiar el criterio temporal del PLC.

No se cambio ni reinicio produccion durante esta revision.

### Correcciones locales a la segunda revision

- Waitress tiene un umbral de salida de 256 KiB y desborde a archivo
  desde 512 KiB; sigue pudiendo escribir un fragmento completo.
- El navegador compara la hora fuente mostrada con la publicada,
  detecta atraso sostenido y solo reconecta hacia el siguiente GOP
  que empieza en o despues del ultimo timestamp mostrado. El arranque
  se posiciona cerca del extremo reciente antes de reproducir.
- NVDEC puede saltar un lote atrasado si encuentra un fotograma clave
  posterior, vigente y del mismo reloj. Los paquetes originales y el
  frame que se selecciona para el PLC no se cambian. Solo se abre un
  replay de GOP de medicion a la vez, con espera limitada.
- Los contadores RTSP se miden antes de los filtros y reportan huecos,
  falta de PTS, espera de fotograma clave, limite de GOP y fuente vieja.
- Prueba aislada Edge/Waitress/L40S: se detuvo la alimentacion al
  reproductor durante 4.2 s. Reconecto pasando un limite de timestamp,
  mostro 15 frames nuevos y no retrocedio ni genero errores JavaScript.
  Reporte `outputs/diagnostics/forward_recovery_browser_20261201_005225.json`.
  Falta validar este cambio en produccion.

### Despliegue y comparacion de un espectador, 19:00-19:01 America/Chicago

- Misma VM, perfil H.264 a 2880x2160 y un navegador Edge de prueba.
  La referencia uso los JS previos guardados en el paquete de despliegue.
  Se descarto la prueba inicial que detecto dos espectadores.
- Antes: 19.85 FPS presentados, 1916 ms de edad p50 y pausa maxima
  de 2233 ms. Despues: 16.82 FPS, 1532 ms p50 y pausa maxima de
  1150 ms. La pausa p95 fue mayor (67 a 102 ms). La captura cayo
  de 22.32 a 20.84 FPS en las dos muestras; no se aislo una mejora
  general de fluidez. No hubo retrocesos ni errores JavaScript.
- En el tramo posterior, los 515 paquetes que entrego el demuxer
  ingresaron al buffer. Hubo 11 huecos nativos adicionales superiores
  a 100 ms, hasta 1033 ms; ninguno de esos paquetes se descarto en los
  filtros de la app. Falta distinguir camara, transporte y demux.
- SQLite con `quick_check=ok`, calibracion intacta y los 542 eventos
  anteriores sin cambios. Tres cortes nuevos conservaron la misma
  imagen en timeline y History: offsets de -28.014, -2.910 y -24.728 ms
  respecto a OPC. No se verifico el verde de esos cortes en pantalla.
- Reportes: `outputs/diagnostics/forward_browser_one_before_20261201_010003.json`,
  `outputs/diagnostics/forward_browser_one_after_20261201_010115.json` y
  `outputs/diagnostics/forward_release_20261201_005910Z/post_deploy_audit.json`.

### Causa de rechazos y capacidad de CPU, 19:09-19:14 America/Chicago

- De 32 registros posteriores al despliegue, 30 quedaron alineados y
  dos se rechazaron por ausencia de una imagen dentro de tolerancia.
  A las 19:04:20, OPC llego en 13.33 ms, durante una reconexion que dejo
  7.30 s entre frames validos. A las 19:12:53, OPC llego en 1.02 ms,
  pero hubo un hueco de 2.03 s en el PTS nativo de la misma sesion:
  el frame previo estaba a -158.07 ms. No se uso otra imagen.
- En dos ventanas pasivas, 40 y 50 s, se registraron 26 huecos nativos
  mayores de 100 ms, cero descartes de los filtros de captura y cero
  espectadores. En la primera ventana, la mediana de CPU con huecos
  fue 45.5%, frente a 70.5% sin ellos. El muestreo a un segundo no
  descarta picos, saturacion de un solo vCPU ni espera en VMware.
- Una lectura TCP independiente en la misma VM produjo 28.98 FPS
  y un hueco maximo de 0.67 s. En varias ventanas con huecos en
  produccion, la conexion independiente mantuvo huecos de 50-67 ms.
  En otras tambien tuvo huecos. Esto no distingue camara, red,
  depacketizacion ni servicio de CPU por sesion.
- Lectura OPC independiente: 193/193 muestras Good; RTT p50 38 ms,
  p95 274 ms y maximo 1026 ms. El RTT de consulta no es atraso del
  flanco. En los 30 eventos aceptados, la entrega del timestamp
  tuvo mediana de 1.09 ms, maximo de 19.62 ms.
- Sondeos RTSP separados de unos 14 s utiles: TCP actual, 29.83 FPS
  sin huecos mayores de 100 ms; TCP con buffer por defecto, 29.39 FPS
  y un hueco de 300 ms; UDP, 29.86 FPS sin huecos mayores de 100 ms.
  Son muestras breves y distintas; no sustentan cambiar el transporte.
- Siguiente prueba: comparar RTSP simultaneamente desde otra maquina
  en la misma red y pedir al administrador de VMware las series de
  CPU Ready y uso por vCPU del mismo intervalo. No atribuir ambos
  rechazos a falta de vCPU ni ampliar capacidad solo por este resultado.

Reportes locales: `delay_root_cause_20261201_011137.json`,
`delay_opc_independent_20261201_011251.json` y
`delay_transport_variants_20261201_011436.json`. No se cambiaron ni
reiniciaron la aplicacion ni los equipos.

### Recuperacion RTSP

- Las pruebas de apertura TCP a 2880x2160 y 30 FPS situaron la apertura
  tipica en 0.4-0.7 s y la primera imagen con reloj RTCP verificado
  alrededor de 2.4-2.5 s con la configuracion actual. Acortar el GOP,
  conservar paquetes de sondeo o ampliar el buffer TCP no mostro una
  mejora repetible de la primera imagen valida. Se conserva el perfil.
- Tras una sesion estable, el reintento empieza en 250 ms, frente al
  segundo fijo anterior. Las sesiones que fallan repetidamente esperan
  500 ms, 1 s y hasta 2 s para no saturar la camara. No cambian el
  timeout de lectura, los relojes requeridos ni la tolerancia del PLC.
- `camera.rtsp_recovery` mide la apertura, el primer fotograma clave y
  el primer timestamp verificado respecto al inicio del intento.
  `camera.last_rtsp_disconnect` conserva el motivo y la espera del
  ultimo fallo. Esto reduce el tiempo sin video tras perder la sesion,
  no recupera fotogramas que falten dentro de una sesion abierta.

Reportes locales: `axis_restart_ab_20261201_011812Z.json` y
`axis_tcp_buffer_ab_20261201_011952Z.json`.

### Huecos bajo atraso de lectura

- En una conexion TCP de prueba, pausar el lector 1.3-1.7 s reprodujo
  saltos en el PTS similares a los de produccion. Los cinco ensayos con
  buffer TCP normal y los cinco con 8 MiB tuvieron huecos. Esto prueba
  el efecto de una pausa, no que el CPU haya provocado cada pausa real.
- UDP con 16 MiB, hasta 512 paquetes de reordenamiento y 50 ms de
  espera no tuvo huecos mayores de 100 ms ni corrupcion marcada en tres
  pausas equivalentes. En una pausa de 1.7 s la referencia RTCP no estuvo
  disponible en todos los fotogramas; no se relaja la validacion.
- El launcher de Windows permite volver a TCP con `-SourceRtspTransport tcp`.
  El argumento de Python `--source-rtsp-transport` solo cambia el ingreso
  de captura H.264 con reloj de origen. No cambia MP4 en el navegador,
  el modelo, la resolucion, el PLC ni el criterio de medicion.
- La prueba UDP independiente durante 75 s obtuvo 30.00 FPS verificados,
  edad de captura p50 de 170 ms y un hueco maximo de 50.01 ms. NVDEC
  decodifico el PTS exacto a 2880x2160. En la misma ventana el lector
  TCP de produccion acumulo dos huecos de mas de 100 ms.
- Desplegado a las 19:38 America/Chicago. Con un espectador Edge en la
  VM, 29.95 FPS de entrada y 24.24 FPS mostrados, sin huecos de origen
  mayores de 100 ms, retrocesos ni reinicios de decoder/encoder. La
  mediana de edad del fotograma mostrado fue 1.21 s y la pausa maxima
  1.23 s. La muestra anterior con TCP dio 24.35 y 15.85 FPS,
  respectivamente; con tres cortes, frente a ninguno en la ventana UDP.
- En una segunda prueba UDP con un espectador y cortes reales hubo
  30.00 FPS de entrada y 25.49 FPS mostrados, sin huecos de origen
  mayores de 100 ms. La mediana de edad en pantalla fue 1.13 s.
  El verde y el JPEG de History coincidieron en el timestamp exacto
  en los dos cortes observados en el navegador.
- Se auditaron ocho cortes desde el despliegue UDP, sin rechazos.
  Las imagenes seleccionadas quedaron entre 9.55 y 33.06 ms antes del
  timestamp OPC. Los 599 eventos previos, sus filas relacionadas y la
  calibracion se conservaron sin cambios; SQLite paso `quick_check`.

Evidencia en `outputs/diagnostics/rtsp_recovery_release_20261201_012048Z`
y `outputs/diagnostics/udp_release_20261201_013805Z`.

### Estabilidad de la presentacion, 1 de diciembre

- Se observaron cierres repetidos alrededor de los 15 s de abrir el Live,
  mientras seguia la misma sesion RTSP. En una prueba aislada, omitir el
  heartbeat reprodujo el cierre con una cola vacia. Un stream HTTP activo
  ahora mantiene la demanda del encoder; los 15 s solo aplican a solicitudes
  que aun no tienen stream. La cola por espectador sigue limitada a 24
  fragmentos. El estado separa expiraciones de preparacion, colas llenas y
  cierres o reinicios del stream.
- Recuperar el atraso dentro de la misma epoca de camara limpia referencias
  del decoder existente y salta a un keyframe reciente. No recrea el contexto
  CUDA ni reinicia NVENC. En la prueba L40S sobre video archivado de 2880x2160,
  se codificaron 36 frames de tres GOP sin perder el orden de PTS y un frame
  retenido con anterioridad siguio dando los mismos pixeles.
- No se modifican la entrada UDP, los limites de sincronizacion, el modelo
  ni la calibracion. Una reconexion real de la camara o un reloj no verificado
  siguen cerrando la previsualizacion segun los limites anteriores.
- Prueba HTTP aislada con Waitress: 39 s, 1099 fragmentos consecutivos y
  cero heartbeats; cerrar el socket libero la demanda. En produccion, el
  espectador existente mantuvo una sola sesion durante 64 s, sin cierres ni
  reinicios, con 29.9 FPS de entrada. No se abrio un segundo navegador.
- Ocho cortes posteriores al despliegue quedaron sincronizados por
  NVDEC compartido, entre 0.42 y 32.78 ms antes de OPC. SQLite paso
  `quick_check`; la calibracion y los eventos retenidos no cambiaron.
  Los eventos mas antiguos salieron solo por la retencion normal de 1000.
  Evidencia: `outputs/diagnostics/live_stability_release_20261201_165642Z`.

### Integridad de fotogramas, 1 de diciembre

- Los registros 458, 497 y 505 mostraron franjas en el JPEG guardado,
  aunque el timestamp del fotograma era valido. Un fotograma clave H.264
  truncado reprodujo las mismas franjas en NVDEC sin `is_corrupt`.
- La sonda UDP encontro 388 avisos de perdida RTP, con cero paquetes
  marcados como corruptos. La comparacion ordenada TCP/UDP/UDP con mayor
  reordenamiento/TCP encontro 0/90/78/0 datagramas perdidos informados.
  Ambos ensayos TCP conservaron 2880x2160, unos 30 FPS y un hueco maximo
  de 50.02 ms. Se adopta TCP para privilegiar la integridad de la imagen.
- Si el fotograma exacto seleccionado contiene el patron de franjas
  repetidas observado, se conserva el rechazo sin inferencia ni JPEG.
  No se sustituyen pixeles ni timestamps. No se modificaron la resolucion,
  la calibracion ni la tolerancia de sincronizacion.
- El proceso de produccion no admite UDP. La comprobacion rechazo los seis
  fotogramas crudos truncados de prueba y acepto los tres originales.
  En la revision ampliada se confirmaron 10 JPEG con franjas de 184.

### Aislamiento del reproductor

El incidente del 1 de diciembre dejo Waitress sin respuesta aunque su puerto
seguia abierto. La captura de stacks mostro el hilo del encoder reteniendo el
GIL en la entrega de un frame. Produccion aisla NVDEC/NVENC del reproductor en
un proceso supervisado; no abre otra conexion RTSP. Si deja de publicar, el
servidor reinicia solo ese proceso. Timeouts: 10 s de apertura y 5 s sin frames
una vez abierto. La medicion sigue seleccionando por RTCP y OPC y decodifica
el GOP nativo del PTS elegido, sin compartir superficies del reproductor.

Al detectar paquetes con mas de 3 s de atraso, el lector descarta ese GOP.
Solo vuelve a publicar a partir de un keyframe limpio y con reloj verificado;
si no reaparece el reloj fresco en 1 s, reabre TCP. El supervisor no atribuye
la falta de video al proceso hijo cuando no llegan frames recientes de camara.
Si el navegador se queda sin fotogramas reproducibles y ya tiene otro tramo
en buffer, reanuda desde este solo si su timestamp fuente esta verificado y
no retrocede. La marca verde sigue ligada al fotograma efectivamente mostrado.
Con atraso sostenido intenta primero avanzar a un timestamp verificado del
buffer actual. La espera inicial de NVENC reintenta la configuracion durante
un plazo acotado sin recrear el reproductor.
Una pausa de entrada no reinicia por si sola el muxer dentro del proceso hijo.

## 1. Decision recomendada

Separar adquisicion de video, recepcion PLC, procesamiento de vision y servicio
web/persistencia. Son procesos locales persistentes, no microservicios remotos.
El servidor web no debe ser el propietario de la camara ni del modelo GPU.

El cambio importante es de responsabilidades, aislamiento y contratos de datos.
Cambiar Flask por FastAPI, aumentar threads, eliminar codigo inactivo o migrar
SQLite no demuestra por si solo una mejora del video ni de la sincronizacion.

Primero extraer el motor actual FFmpeg/PyAV a un proceso de medios independiente
para tener una referencia comparable. Probar GStreamer como motor alternativo
con las mismas condiciones y aceptar el cambio solo si mejora las mediciones
sin perder el reloj original. No desarrollar codecs o un muxer desde cero.

## 2. Hallazgos comprobados

La inspeccion incluye `live_mvp_app.py`, `camera_source_clock.py`,
`live_timed_presentation.py`, `live_video_timing.py`, `live_media_gateway.py`,
`run_live_mvp_production.py`, `tx2_sqlite_database.py`, `torch_cuda_geometry.py`,
los clientes Live/History y las guias de integracion/despliegue.

| Area | Evidencia | Consecuencia |
| --- | --- | --- |
| Aislamiento | Camara, PLC, GPU, API, retencion y reconciliacion viven en un proceso Python con varios threads. | Comparten recursos del proceso; los threads no proporcionan aislamiento frente a toda contencion. No se ha demostrado que el GIL sea la causa unica. |
| FPS | `camera.fps` y `live_stream.fps` publican la configuracion solicitada. | Un valor de 30 no certifica 30 frames recibidos, utilizables o presentados. |
| Buffer | 60 entradas a 30 FPS equivalen aproximadamente a dos segundos, aunque se solicitan tres segundos. | La cobertura efectiva debe medirse por timestamp, no inferirse del parametro. |
| Retencion | `_enforce_retention()` lee todos los sidecars despues de un evento. Una prueba de solo lectura encontro 355 JSON, 19.17 MiB, 65.3 ms de listado y 337.9 ms de lectura/parseo. | Trabajo proporcional a todo el historial en vez de a los cambios nuevos. |
| Reconciliacion | `DatabaseReconciler.sync_once()` vuelve a recorrer los sidecars y puede recorrerlos otra vez para comparar IDs. | Trabajo repetido, incluso cuando no hay cambios. |
| Frames GPU | Se conservan cuatro superficies decodificadas. Si no esta la seleccionada, `EncodedCameraFrame.to_ndarray()` crea un decoder y recorre su GOP. | Existe una ruta de decodificacion repetida; falta medir su frecuencia antes de atribuirle todos los fallos. |
| Medicion de latencia | En 20 capturas recientes, la mediana recepcion-frame a resultado fue 181.85 ms; la mediana del temporizador reportado fue 110.9 ms. La mediana de la diferencia por evento fue 72.85 ms. | El temporizador no cubre toda la espera y decodificacion previas. Esa diferencia no es una medicion aislada de NVDEC. |
| Evidencia | En tres ejemplos recientes, generar el overlay costo 39.77-55.07 ms y ocurre antes de publicar el resultado completo. | El dibujo de evidencia retrasa numeros que ya pueden estar calculados. No es un benchmark p95. |
| Web | Los generadores MP4 largos comparten el pool WSGI con las consultas de API. El launcher configura 16 threads; el entry point tiene default de ocho. | Cada stream ocupa un worker de aplicacion mientras dura. Es un limite de concurrencia, aunque Waitress haga el I/O de sockets de forma asincrona. |
| Consultas | Live consulta analisis cada 100 ms y estado cada segundo. La respuesta incremental estable medida fue 5751 bytes y unos 2 ms de mediana. | El coste crece con los espectadores; un push por cambio evita peticiones sin cambios. No se observo una respuesta gigante en cada consulta estable. |
| Arranque de UI | La primera respuesta puede incluir 64 eventos, unos 139 KB en la observacion. | Es recuperacion inicial; no se debe confundir con el trafico incremental normal. |
| Estado | Cada consulta de estado hace `database.health()`, que abre una conexion SQLite. | Se puede compartir una muestra periodica de salud en vez de repetirla por navegador. |
| Reloj OPC | La validacion actual rechaza una muestra si su recepcion esta mas de 250 ms despues del SourceTimestamp. | Una entrega tardia no demuestra por si sola que el reloj fuente este mal. Deben separarse ambas calidades. |
| Codigo legado | La implementacion de clips permanece junto al modo snapshot. | Aumenta complejidad de mantenimiento, pero codigo no ejecutado no explica por si mismo el consumo de CPU. |

La revision no demuestra todavia por que faltaron frames temporalmente validos
en cada rechazo. El scan de JSON es un coste confirmado, no una prueba de causa
unica para los offsets de 157-585 ms. La instrumentacion de buffer agregada
localmente sigue sin desplegarse y sus 19 pruebas enfocadas pasaron.

## 3. Arquitectura objetivo

```text
AXIS RTSP -> [A. Motor de medios persistente]
              | reloj fuente + buffer acotado + NVDEC
              |-> frame fijado -> memoria compartida -> [C. Vision]
              |                                      TensorRT + geometria
              |-> NVENC unico -> stream compartido ------+-------> Live
              ^                                         |
              | seleccionar por UTC / frame_id           | resultado
PLC OPC UA -> [B. Recepcion y coordinacion PLC]            v
                                          [D. API + eventos + escritor]
                                             |-> SQLite / evidencia
                                             |-> History
                                             +-> WebSocket -> diagrama/estado
```

Los componentes A-D tienen ciclo de vida y reinicios independientes. No se crea
un proceso por usuario, por frame ni por corte. No se introduce Kafka, Redis o
un sistema de tareas distribuido para una sola camara.

### A. Motor de medios

- Una conexion AXIS con perfil estable a 2880x2160 y 30 FPS solicitados.
- Buffer comprimido por duracion fuente y limite de bytes, conservando las
  referencias H264 necesarias. Retener 3-5 segundos no significa reproducir
  el video con ese retraso.
- Un decoder persistente. Reservar el frame seleccionado hasta que lo consuma
  vision; no depender de que siga en una cache oportunista de cuatro frames.
- No aumentar sin limite las referencias a superficies del decoder: usar un
  pool propio acotado para frames reservados y liberar cada reserva.
- Transferir a RAM solo la imagen seleccionada. Para BGR completo son
  18,662,400 bytes por imagen; no enviarlos 30 veces por segundo mediante JSON.
- Un encoder de presentacion compartido. No convertir cada frame a BGR/JPEG
  para mostrar Live. Mantener el tiempo original aunque se rebaje el PTS de
  transporte a un origen distinto.
- Colas separadas y acotadas para video y mediciones. Un navegador lento no
  puede frenar la captura. No descartar P-frames arbitrariamente rompiendo H264.
- El callback de adquisicion no consulta SQLite, no hace HTTP, no ejecuta YOLO
  y no escribe al disco.
- Mantener separados el watchdog de recepcion, la calidad del reloj y el
  atraso de presentacion. Un consumidor de Live atrasado no debe provocar que
  se cierre una conexion de camara que sigue recibiendo correctamente.
- Comparar TCP/UDP con perdida, jitter y recuperacion medidos; no cambiar a UDP
  solo por esperar menos latencia. Revisar el perfil AXIS, GOP y low-latency
  sin modificar encuadre, zoom, resolucion ni calibracion.

FFmpeg documenta NVDEC/NVENC con superficies CUDA y sin escalado en su
[guia NVIDIA](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/ffmpeg-with-nvidia-gpu/index.html).
Esta capacidad ya existe en parte en el MVP; se conserva y aisla, no se presenta
como una nueva aceleracion inventada por la V2.

### B. PLC y coordinacion temporal

- Evaluar una suscripcion OPC UA de cambios con SourceTimestamp, StatusCode,
  intervalo de muestreo revisado por el servidor y cola suficiente para flancos.
  Conservar polling supervisado como alternativa si el servidor no cumple.
- No asumir que suscripcion significa una marca de tiempo de ejecucion del
  PLC ni que el servidor puede observar pulsos mas breves que su muestreo.
- Detectar secuencias perdidas, overflow, reconexiones y nueva linea base sin
  inventar flancos de recuperacion. Conservar orden e idempotencia.
- Registrar el evento y armar una seleccion temporal. Esperar a que la linea de
  tiempo de camara cruce el objetivo; no tomar simplemente el ultimo frame que
  habia al recibir el mensaje.
- Distinguir reloj fuente invalido, entrega tardia, frame ausente y procesamiento
  tardio. Una marca fuente preservada no certifica exactitud absoluta del reloj.
- No ampliar la tolerancia de 100 ms para esconder huecos. La posibilidad de
  aceptar entregas OPC tardias requiere verificar reloj, cobertura del buffer y
  trazabilidad del frame, no solo cambiar el limite de 250 ms.

La OPC Foundation define los intervalos y colas negociados de
[MonitoredItems](https://reference.opcfoundation.org/specs/OPC-10000-4/5.13.2.2)
y la deteccion de mensajes perdidos en el
[modelo de suscripciones](https://reference.opcfoundation.org/specs/OPC-10000-4/5.14.1).
No se ha probado aun ese contrato con una suscripcion nueva en este servidor.

### C. Vision persistente

- TensorRT FP16 actual, inicializado una sola vez; trabajo unicamente por evento.
- Mantener la geometria CPU actualmente seleccionada hasta que un benchmark
  equivalente demuestre que CUDA mejora el conjunto. Evitar GPU->CPU->GPU
  repetidos por ROI solo por querer usar la GPU en todos los pasos.
- Recibir una referencia de memoria compartida y el frame_id, no volver a abrir
  la camara ni a elegir otra imagen dentro de la inferencia.
- Emitir primero el resultado numerico. Generar overlay y JPEG en una tarea de
  evidencia aparte con el mismo frame reservado y la misma configuracion.
- Extraer las funciones de vision reutilizables del backend Flask del tool.
  Tool y produccion consumen la misma biblioteca, no los globals de otra app web.
- Configuracion inmutable por revision: modelo, homografia, ROI, calibracion y
  reglas asociadas al evento. No mezclar archivos leidos antes y despues de un
  cambio del operador bajo una sola huella de configuracion.

La memoria compartida de Python evita serializar la imagen completa en cada
mensaje, pero necesita control de propiedad y liberacion; no es automaticamente
interoperabilidad de superficies CUDA entre procesos. Ver
[SharedMemory](https://docs.python.org/3.14/library/multiprocessing.shared_memory.html).

### D. Web, persistencia y mantenimiento

- API y gateway de video/eventos sin imports del modelo GPU y sin propiedad de
  la captura. Evaluar ASGI para conexiones largas; no ejecutar vision en su loop.
- WebSocket con eventos versionados: recibido, frame_fijado, resultado y
  persistido. Al reconectar, snapshot de estado mas cursor para recuperar huecos.
- Un escritor SQLite serializa las transacciones y correcciones; el historial
  usa consultas paginadas por indice. Mantener SQLite local en WAL.
- SQLite es la fuente de verdad; los sidecars son exportacion/compatibilidad,
  no la lista que se reescanea para reconstruir la base en cada corte.
- Importar legado al inicio y procesar nuevos archivos modificados cuando
  corresponda. Retencion por indice, fuera del camino de captura. No borrar
  filas solo porque una enumeracion transitoria de archivos no las encontro.
- Imagenes atomicas y estados pendientes recuperables tras un reinicio.
  Registrar un evento una sola vez aunque se repita su notificacion.
- Estado de salud muestreado una vez y compartido. Diferenciar disponibilidad
  actual de un rechazo historico, sin ocultar el rechazo.
- Actualizar texto/DOM del navegador solo cuando cambie el estado. Mantener
  el callback por frame para relacionar tiempo de video con el evento, no para
  reconstruir continuamente los mismos textos o volver a pedir resultados.
- Separar tiempo fuente del reloj de la computadora cliente. `Date.now()` de
  un espectador no verifica los relojes de AXIS/OPC; una estimacion de desfase
  cliente-servidor solo ayuda a diagnosticar latencia, no a cambiar la medicion.
- Conservar las URLs externas y rutas de assets. Credenciales solo en el
  servidor; IPC local con limites, validacion y acceso restringido.

El [disenio de Waitress](https://docs.pylonsproject.org/projects/waitress/en/stable/design.html)
explica el pool fijo de workers y la espera cuando se agota.
[Uvicorn](https://uvicorn.dev/server-behavior/) documenta control de flujo ASGI;
no sustituye la necesidad de limitar las colas por cliente.
[SQLite WAL](https://sqlite.org/wal.html) permite lectores concurrentes con el
escritor, pero solo un escritor a la vez. No requiere migrar a otro motor para
corregir estos recorridos de archivos.

## 4. GStreamer, FFmpeg y transporte al navegador

| Alternativa | Ventaja | Riesgo o condicion | Decision |
| --- | --- | --- | --- |
| FFmpeg/PyAV aislado | Reutiliza el decoder/encoder y la referencia PRFT ya probados. | El proceso actual debe dejar de alojar web y mantenimiento; medir esperas y copias. | Referencia inicial y camino de migracion conservador. |
| GStreamer nativo | RTSP/RTCP, colas, ramificaciones y plugins CUDA existentes. | No instalado aqui; hay que probar DLLs, driver TCC, metadatos y latencia real. | Candidato de motor V2, condicionado al benchmark. |
| DeepStream en una plataforma soportada | Pipeline NVIDIA de medios e inferencia sobre GStreamer/TensorRT. | La ruta dGPU documentada evaluada usa Ubuntu y una matriz concreta de CUDA/driver/TensorRT; implica infraestructura y adaptar la vision. | Alternativa futura, no reemplazo directo de este Windows para una sola camara. |
| WebRTC | Transporte orientado a tiempo real. | La prueba previa local fue peor y no expuso un reloj fuente utilizable. Tambien requiere validar la red de medios. | No elegir solo por el nombre del protocolo. |
| MP4 fragmentado + PRFT | El cliente actual pudo identificar el frame seleccionado en tres eventos reales. | MSE, software decode y colas del cliente siguen agregando retraso. | Referencia de trazabilidad; servir fuera del pool WSGI del API. |
| JPEG/MJPEG por frame | Implementacion sencilla. | Conversiones y trafico grandes a resolucion completa; no elimina el render por CPU. | No usar como sustitucion principal para 2880x2160 a 30 FPS. |

GStreamer tiene [decoder CUDA H264](https://gstreamer.freedesktop.org/documentation/nvcodec/nvh264dec.html),
[encoder CUDA H264](https://gstreamer.freedesktop.org/documentation/nvcodec/nvh264enc.html)
y [colas configurables](https://gstreamer.freedesktop.org/documentation/coreelements/queue.html).
Su [rtspsrc](https://gstreamer.freedesktop.org/documentation/rtsp/rtspsrc.html)
gestiona RTCP, pero su buffer de latencia predeterminado es 2000 ms: instalarlo
y aceptar defaults podria empeorar el problema. La referencia absoluta debe
verificarse segun el reloj realmente anunciado por AXIS; no asumir RFC7273.

La [instalacion documentada de DeepStream para dGPU](https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Installation.html)
define su plataforma y dependencias. No se presupone que el engine TensorRT
actual sea portable sin reconstruccion y pruebas de equivalencia.

La ramificacion conceptual es RTSP -> H264 -> NVDEC -> dos consumidores:
NVENC continuo y reserva por evento. Si se mantiene una copia directa del H264
original para Live, su compatibilidad de perfil y CPU en el navegador tiene
que superar la alternativa NVENC antes de cambiar la ruta.

## 5. Limite de la pantalla local

Hardware observado: VMware, dos procesadores logicos, 16 GiB de RAM, NVIDIA
L40S con 46068 MiB y driver 596.36 en TCC actual y pendiente.

TCC permite el trabajo CUDA actual, pero no habilita Windows graphics para Edge.
NVIDIA distingue TCC y WDDM en su
[documentacion de modos](https://docs.nvidia.com/nsight-visual-studio-edition/reference/#tesla-compute-cluster-tcc).
El intento anterior de cambio no fue soportado en esta configuracion.

Optimizar el backend no soluciona por si mismo el software decode y render del
navegador. Para garantizar la experiencia local hay que validar una ruta
grafica WDDM soportada por la VM/driver o demostrar que la CPU disponible basta
para el video. Mas procesos no crean mas CPU. No se cambia driver, politica RDP,
asignacion GPU, sistema operativo ni hardware sin una ventana especifica.

Un Live que omite frames no puede garantizar que muestre cada frame de medicion
sin cambiar su comportamiento. No retroceder ni congelarlo para disimularlo.
Mantener la marca verde exacta solo cuando el frame se presenta, contabilizar
omisiones y no confundir verde de un intervalo con prueba de que se mostro la
imagen canonica. El alcance del indicador debe quedar explicito en las pruebas.

## 6. Metricas y condiciones de aceptacion

Cada FrameRef debe contener session_id, frame_id, PTS/time_base nativos, UTC
fuente, referencia de reloj/calidad y recepcion monotona. EventRef conserva el
SourceTimestamp OPC, StatusCode, recepcion y revision de configuracion.

Medir separadamente:

- FPS solicitados, recibidos, decodificados, codificados y presentados.
- Huecos de PTS, referencias no disponibles, reinicios y cobertura temporal real.
- Edad fuente al recibir, al decodificar, al enviar y al presentar.
- Espera de seleccion, espera GPU, descarga, vision, overlay, JPEG y transaccion.
- Hits/misses de superficies reservadas; cantidad de decoders y encoders vivos.
- Profundidad/edad maxima de cada cola y omisiones por consumidor.
- Offset UTC camara-OPC separado del retraso de entrega y del procesamiento.

Antes de sustituir produccion:

1. Probar clips existentes y comparar conteos, frentes y medidas sin cambiar
   resolucion, configuracion ni criterios de validez.
2. Verificar con fuente AXIS real que los timestamps sobreviven al motor de
   medios elegido, sin referencias del reloj del encoder como sustituto.
3. Observar al menos 100 senales reales, o declarar la muestra menor. Cada una
   debe tener resultado, descarte sin piezas o rechazo con causa trazable.
4. Probar uno y varios espectadores, ademas de cortes simultaneos con History,
   guardado y retencion. No hacer pruebas de saturacion sobre la linea activa.
5. Comprobar cero retrocesos provocados por PLC y correspondencia de los verdes
   realmente mostrados con el frame_id canonico. Contar los frames omitidos.
6. Registrar p50/p95/p99 y maximos, no solo promedios o FPS configurados. Fijar
   un presupuesto de latencia visual con el resultado del prototipo; no vender
   cero delay ni cero incertidumbre temporal con una camara de 30 FPS y OPC UA.
7. Mantener los 100 ms actuales como limite de aceptacion de frame fuente,
   buscando normalmente el paso observado de 33-50 ms. Cualquier cambio del
   contrato OPC requiere prueba y documentacion propias.
8. Verificar backup SQLite consistente, IDs/medidas/correcciones preexistentes,
   SHA256 de calibraciones y rollback antes y despues del cambio.

## 7. Implementacion y migracion

Fase 1: desplegar diagnostico acotado de frames/colas y corregir temporizadores.
Quitar scans globales por evento y separar publicacion numerica de evidencia.

Fase 2: extraer servicios persistentes con contratos FrameRef/EventRef/ResultRef.
Separar vision pura del tool y poner modelo/configuracion fuera del proceso web.

Fase 3: comparar el motor FFmpeg aislado con GStreamer en un entorno separado,
preservando timestamps, calidad y la politica de frames. Elegir por mediciones.

Fase 4: gateway asincrono para medios/eventos, estado push y clientes lentos
aislados. Mantener frontend, URLs y History compatibles.

Fase 5: validar consola local, cortes y concurrencia; cambio de servicio con
rollback y backup. Solo una instancia escribe eventos de produccion. La V2 en
shadow no modifica PLC ni History.

Se conserva el modelo TensorRT actual, SQLite y sus datos, homografia, ROI,
calibracion, evidencia e historial legado. Los clips siguen desactivados.
El codigo opcional de clips puede modularizarse sin borrar videos anteriores.
Cambiar a SQL Server queda independiente de esta optimizacion.
