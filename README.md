# Calibración de cámara

Este paquete de Python, `calibracion_camara`, calibra una cámara con fotos de un tablero, por el método de [Zhang (2000)](https://doi.org/10.1109/34.888718). La calibración se plantea como el problema de optimización (P1): estimar por máxima verosimilitud los parámetros internos de la cámara, su distorsión y la pose del tablero en cada foto, con todas sus restricciones. Lo resuelve un Levenberg–Marquardt escrito para respetar esas restricciones, y un segundo método (SLSQP) lo comprueba de forma independiente.

Funciona con dos tipos de tablero:

* **ChArUco (recomendado).** Es un tablero de ajedrez con un pequeño código (marcador ArUco) dentro de cada casilla blanca. Cada esquina se identifica por sus marcadores vecinos, así que una foto sirve aunque parte del tablero esté tapada (por una mano, una boquilla o un texto sobreimpreso) o se salga de la imagen.
* **Ajedrez.** Es el tablero clásico. Una foto solo sirve si se ven todas sus esquinas interiores.

Además del ajuste, el programa diagnostica el resultado. Da el error estándar de cada parámetro, avisa de los problemas típicos (orientaciones parecidas, imagen mal cubierta, error alto) y declara la calibración **fiable** o **no fiable**.

---

## 1. Contenido

| Ruta | Qué contiene |
|---|---|
| `calibracion_camara/modelo_camara.py` | Modelo de cámara (intrínsecos con sesgo, distorsión radial), proyección con jacobianos analíticos, exponencial y logaritmo de rotaciones. |
| `calibracion_camara/optimizacion.py` | Levenberg–Marquardt con retracción en $SO(3)$, cotas de caja, prueba de factibilidad y pérdida de Huber. |
| `calibracion_camara/calibracion.py` | Detección del tablero (ajedrez y ChArUco), homografías, solución cerrada, distorsión, refinamiento (P1), diagnóstico y pose de un plano. |
| `calibracion_camara/p1_literal.py` | El problema (P1) escrito tal cual, con sus restricciones explícitas, resuelto con SLSQP (comprobación independiente). |
| `calibracion_camara/plano.py` | Pose de un plano (la superficie de trabajo) respecto a la cámara calibrada, y paso de píxeles a milímetros sobre ese plano. |
| `calibracion_camara/modelos_lente.py` | Tres modelos de lente (estándar, racional y ojo de pez) ajustados con OpenCV, con proyección e inversa escritas en NumPy. |
| `calibracion_camara/validacion.py` | El examen de una calibración: error en fotos retenidas y error de longitud conocida sobre el plano de medida. |
| `calibracion_camara/sintetico.py` | Imágenes sintéticas de un tablero con verdad conocida, para las pruebas. |
| `scripts/generar_tablero.py` | Genera tableros de ajedrez o ChArUco en PDF a tamaño real. |
| `scripts/extraer_fotogramas.py` | Extrae de un video los fotogramas más nítidos. |
| `scripts/calibrar_camara.py` | Calibra a partir de una carpeta de imágenes y guarda `calibracion.json`. |
| `scripts/calibrar_video.py` | Todo en uno: del video del tablero a la comparación de los modelos de lente con validación cruzada (§3.9). |
| `scripts/comparar_modelos_lente.py` | Calibra con los tres modelos de lente y los compara (§3.8). |
| `scripts/demo_modelos_lente.py` | Fabrica fotos sintéticas de una cámara gran angular para probar la comparación. |
| `scripts/demo_calibracion.py` | Demostración con imágenes sintéticas: compara con la verdad, con OpenCV y con SLSQP. |
| `tableros/` | Tableros listos para imprimir (ChArUco y ajedrez, en carta, doble carta, A4 y A3). |
| `tests/` | 33 pruebas automáticas (`pytest`). |

---

## 2. Instalación

Se necesita Python 3.9 o posterior, NumPy y OpenCV 4.7 o posterior; la 4.7 es la primera con el detector ChArUco usado aquí. SciPy solo se usa para la comprobación con SLSQP, matplotlib solo para generar los tableros y pytest solo para las pruebas.

```bash
git clone https://github.com/jcastanoch/CalibracionDeCamara.git
cd CalibracionDeCamara
python3 -m pip install -r requirements.txt
```

En Windows, si `python3` no tiene `pip` (pasa con el Python de MSYS2), se usa el lanzador oficial de Python para Windows con una versión de 64 bits, por ejemplo `py -3.12` en lugar de `python3`:

```powershell
py -3.12 -m pip install -r requirements.txt
```

---

## 3. Uso paso a paso

Todas las órdenes se ejecutan desde la raíz del repositorio. Cada programa explica sus opciones con `--help`. En PowerShell, cada orden va en una sola línea: la barra `\` del final de línea de los ejemplos es para Linux y macOS.

### 3.1 Imprimir el tablero

En `tableros/` hay siete tableros listos para imprimir.

| Archivo | Tipo | Casillas | Lado de la casilla | Marcador | Papel |
|---|---|---|---|---|---|
| `charuco_7x5_32mm_carta.pdf` | ChArUco | 7 × 5 | 32 mm | 24 mm | carta |
| `charuco_7x5_32mm_A4.pdf` | ChArUco | 7 × 5 | 32 mm | 24 mm | A4 |
| `charuco_9x6_40mm_doble_carta.pdf` | ChArUco | 9 × 6 | 40 mm | 30 mm | doble carta (tabloide) |
| `tablero_9x6_23mm_carta.pdf` | ajedrez | 10 × 7 (9 × 6 esquinas interiores) | 23 mm | | carta |
| `tablero_9x6_25mm_A4.pdf` | ajedrez | 10 × 7 | 25 mm | | A4 |
| `tablero_9x6_34mm_doble_carta.pdf` | ajedrez | 10 × 7 | 34 mm | | doble carta |
| `tablero_9x6_34mm_A3.pdf` | ajedrez | 10 × 7 | 34 mm | | A3 |

Cómo imprimir y preparar el tablero:

1. Imprimir en el papel que indica el nombre, en horizontal y a escala **100 %**, sin «ajustar a la página».
2. Comprobar con una regla que la barra de la parte de abajo mide 100 mm. Si no, la impresora escaló la página.
3. Pegar la hoja sobre algo **rígido y plano**, como cartón grueso o una tabla. El método supone que el tablero es exactamente plano, y una hoja sostenida a mano se curva.
4. Medir con calibrador el lado de una casilla y, en el ChArUco, el lado de un marcador (el cuadro negro del código, con su borde). Esas medidas reales, y no las nominales, son las que se pasan al programa.

El error en `--lado-mm` no se nota en el RMS de la calibración, pero pasa entero a las medidas en milímetros: si se escalan todos los puntos del tablero por un factor $s$, los intrínsecos no cambian y las traslaciones se multiplican por $s$. Un tablero declarado 3 % más grande de lo que es da todas las distancias 3 % más grandes.

Para otros tamaños:

```bash
python3 scripts/generar_tablero.py --charuco 7x5 --lado-mm 32 --marcador-mm 24 --pagina carta --salida charuco.pdf
python3 scripts/generar_tablero.py --columnas 9 --filas 6 --lado-mm 25 --pagina A4 --salida tablero.pdf
```

Con `--charuco C x F` se cuentan **casillas**. Con `--columnas` y `--filas`, del tablero de ajedrez, se cuentan **esquinas interiores**.

### 3.2 Tomar las imágenes

Se pueden tomar fotos o grabar un video y extraer después los fotogramas (§3.3). En los dos casos:

* **La cámara no cambia.** Se usan la misma resolución con la que se va a medir, el enfoque fijo y el zoom fijo. En un celular hay que **desactivar la estabilización de video** y **bloquear el enfoque**, porque la estabilización recorta y deforma cada fotograma de forma distinta y el autoenfoque cambia la focal. Con cualquiera de las dos, cada fotograma es en la práctica una cámara distinta, y el modelo supone una sola.
* **Las imágenes salen de la cámara, sin recortar.** Una captura de pantalla recortada a mano tiene su propio desplazamiento del centro óptico (§6.3), y no sirve. Una grabación de la pantalla completa, sin mover ni redimensionar la ventana, sí sirve, pero la calibración obtenida vale solo para ese mismo encuadre de pantalla.
* **El tablero está quieto en cada toma.** Si es un video, se deja quieto un segundo en cada posición.
* **Hay orientaciones variadas.** El tablero se inclina hacia distintos lados, hasta unos 45°. Si todas las fotos lo muestran paralelo a la imagen, la focal queda mal determinada.
* **Se cubre toda la imagen.** Entre todas las fotos, el tablero debe pasar por el centro, los bordes y las cuatro esquinas de la imagen, porque la distorsión es mayor lejos del centro.
* **Hacen falta suficientes imágenes:** de 15 a 40 útiles.

### 3.3 Extraer los fotogramas de un video

```bash
python3 scripts/extraer_fotogramas.py video.mp4 30 fotos
```

El programa guarda, de cada tramo de 30 fotogramas, el más nítido (el de mayor varianza del laplaciano) en la carpeta `fotos`, con nombres `fNNNNN.png`. El número es el del fotograma en el video. Conviene elegir el tramo para obtener de 20 a 40 imágenes; por ejemplo, para un video de 7.5 minutos a 30 fps (13 500 fotogramas), un tramo de 400.

### 3.4 Calibrar

Con un tablero ChArUco:

```bash
python3 scripts/calibrar_camara.py "fotos/f*.png" --charuco 7x5 --lado-mm 32 --marcador-mm 24 \
        --sin-gamma --salida calibracion.json --guardar-esquinas revision/
```

Con un tablero de ajedrez:

```bash
python3 scripts/calibrar_camara.py "fotos/f*.png" --columnas 9 --filas 6 --lado-mm 23 \
        --sin-gamma --salida calibracion.json --guardar-esquinas revision/
```

Opciones principales:

* `--sin-gamma` fija el sesgo $\gamma=0$, es decir, ejes de píxel perpendiculares. Es lo físicamente correcto en cualquier sensor moderno, y se recomienda salvo que haya razones para estimarlo.
* `--coef-dist {0,1,2}` es el número de coeficientes de distorsión radial (2 por defecto).
* `--huber 1` usa la pérdida robusta de Huber con escala de 1 px (§5.4).
* `--guardar-esquinas CARPETA` guarda cada imagen usada con las esquinas dibujadas.

### 3.5 Leer el resultado

El programa muestra primero una línea por imagen, `[12/40] f01234.png: tablero` o `sin tablero`, y después:

* **Los parámetros con su error estándar** (§5.5): $\alpha,\beta$ (focales en píxeles), $\gamma$ (sesgo), $u_0,v_0$ (centro óptico) y $k_1,k_2$ (distorsión radial).
* **El RMS de reproyección**, que es la distancia cuadrática media entre las esquinas detectadas y las que predice el modelo. Por debajo de 0.5 px es bueno, y por encima de 1 px indica un problema: tablero no plano, imágenes movidas o desenfocadas, o una cámara que cambia entre fotos.
* **El RMS por imagen.** Si un grupo de imágenes tiene errores mucho mayores que el resto, el problema está en esas imágenes (por ejemplo, un tramo del video con el tablero en movimiento). Las imágenes cuyo error supera $\max\{3\cdot\mathrm{mediana},1\}$ px se descartan solas, y el programa lo dice en `AVISO: se descartaron las imágenes [...]`.
* **La tabla de convergencia** del Levenberg–Marquardt y el estado de las restricciones.
* **Los avisos y el veredicto.** Si algún aviso es grave, la calibración se marca **NO FIABLE**, se guarda así en el archivo y el programa termina con código de salida 2.

En la carpeta de `--guardar-esquinas`, cada esquina detectada aparece como una cruz verde y la que predice el modelo como un círculo rojo. Solo aparecen las imágenes **usadas**: las que no tenían tablero y las descartadas por error alto no están.

### 3.6 Pose de la superficie de trabajo

Con la cámara ya en su posición definitiva, se apoya el tablero sobre la superficie que se quiere medir (por ejemplo, la cama de una impresora), se toma una foto y se agrega a la orden de calibración:

```bash
... --foto-plano tablero_en_mesa.png --altura-mm 0 --salida-plano plano.json
```

`plano.json` guarda la pose $(R,t)$ del plano del tablero respecto a la cámara (§5.7). `--altura-mm` desplaza el plano medido paralelamente al del tablero, en milímetros hacia la cámara. Por ejemplo, para medir sobre la superficie en la que se apoyó un tablero de grosor $e$, la altura es $-e$.

### 3.7 Desde Python

```python
import cv2
from calibracion_camara import calibrar_imagenes, cargar_camara, TableroCharuco

imagenes = [cv2.imread(r) for r in rutas]
res, indices = calibrar_imagenes(imagenes, None, None, charuco=TableroCharuco(7, 5, 32.0, 24.0),
                                 estimar_gamma=False)
print(res.resumen())
res.guardar("calibracion.json")

camara = cargar_camara("calibracion.json")         # objeto Camara
uv = camara.proyectar(R, t, puntos_mm)               # proyección de puntos de un plano
```

### 3.8 Comparar modelos de lente: estándar, racional y ojo de pez

El tablero solo aporta parejas de datos: dónde está cada esquina en el tablero (mm) y dónde aparece en la foto (px). Qué modelo de lente se ajusta a esas parejas lo decide el programa, así que con las mismas fotos se pueden ajustar varios modelos y compararlos. `scripts/comparar_modelos_lente.py` ajusta tres, los de OpenCV.

En los tres, un punto $P=(P_1,P_2,P_3)$ en el sistema de la cámara se lleva primero a las coordenadas de una cámara ideal sin lente, $(x,y)=(P_1/P_3,\ P_2/P_3)$, con $r^2=x^2+y^2$. Luego el lente lo desplaza a $(x_d,y_d)$ y al final se pasa a píxeles: $u=f_x x_d+c_x$, $v=f_y y_d+c_y$.

1. **Estándar** (Brown–Conrady, 5 coeficientes). El factor radial es un polinomio, y $p_1,p_2$ son la distorsión tangencial (lente algo inclinado respecto al sensor):

$$
x_d = x\left(1+k_1r^2+k_2r^4+k_3r^6\right) + 2p_1xy + p_2\left(r^2+2x^2\right).
$$

2. **Racional** (8 coeficientes). Igual, pero el factor radial es un cociente de polinomios, que puede seguir una distorsión fuerte hacia las orillas sin crecer sin control:

$$
\frac{1+k_1r^2+k_2r^4+k_3r^6}{1+k_4r^2+k_5r^4+k_6r^6}.
$$

3. **Ojo de pez** (Kannala–Brandt, 4 coeficientes). Usa el ángulo $\theta=\arctan r$ entre el rayo y el eje óptico en lugar de $r$, y sirve aunque los rayos lleguen cerca de 90° del eje:

$$
\theta_d=\theta\left(1+k_1\theta^2+k_2\theta^4+k_3\theta^6+k_4\theta^8\right),\qquad (x_d,y_d)=\frac{\theta_d}{r}\,(x,y).
$$

Con `--modelos ...,p1` se agrega también el modelo de (P1) de este paquete, como referencia.

**Las tres notas de cada modelo.**

* **RMS de calibración** (px). Se calcula con las mismas fotos con que se ajustó. Es la nota de «tarea»: más parámetros siempre la bajan, aunque no midan mejor, así que no sirve para elegir.
* **RMS en fotos retenidas** (px). Antes de calibrar se aparta una de cada cuatro fotos (o las que se den con `--validacion`). Con la cámara ya calibrada se estima solo la pose del tablero en cada una y se mide el error. Se reporta también por zona de la imagen: centro, medio y orilla (menos de 1/3, de 1/3 a 2/3 y más de 2/3 de la media diagonal). Si crece en la orilla, el modelo extrapola mal allí.
* **Error de longitud conocida** (mm). Una foto del tablero apoyado sobre el plano donde se va a medir (`--plano`) fija dónde está ese plano. Luego, en otras fotos con el tablero movido y girado sobre el mismo plano (`--prueba`), cada esquina se lleva a milímetros sobre el plano y se comparan las distancias entre esquinas (separadas al menos dos casillas) con las reales. Con cada error $e=L_{\mathrm{medida}}-L_{\mathrm{real}}$ se reportan el sesgo (promedio de $e$), la desviación estándar y el máximo de $|e|$. La pose del plano sale de una foto y las longitudes de otras, así que la prueba no se califica a sí misma.

Además, `--longitudes medidas.csv` admite longitudes medidas aparte, con una regla o el calibrador apoyado sobre el plano. Cada fila da los píxeles de los dos extremos (se pueden leer con el puntero en Paint) y la longitud real:

```text
imagen,u1,v1,u2,v2,mm
regla_1,412.5,300.0,498.0,310.5,50.0
```

El programa recomienda el modelo con menor error de longitud, $\sqrt{\mathrm{sesgo}^2+\mathrm{desv}^2}$, o, si no hay datos de longitud, el de menor RMS en fotos retenidas. Si dos modelos difieren en menos de 10 %, prefiere el de menos parámetros.

**Qué fotos tomar.**

1. *Calibración*: de 20 a 40 fotos con el tablero en toda la imagen, sobre todo en las orillas y esquinas, inclinado en varias direcciones. Son las zonas que más pesan en un lente gran angular.
2. *Plano*: con la cámara en su posición de trabajo, una foto del tablero apoyado sobre la superficie que se va a medir (por ejemplo, encima de una capa ya impresa).
3. *Prueba*: con la cámara en la misma posición, de 5 a 10 fotos con el tablero movido y girado sobre esa misma superficie, pasando por la zona donde se mide.

**Orden** (en PowerShell, una sola línea y `py -3.12` en lugar de `python3`):

```bash
python3 scripts/comparar_modelos_lente.py "fotos/*.png" --charuco 7x5 --lado-mm 32 --marcador-mm 24 \
        --plano plano/tablero_en_plano.png --prueba "plano/prueba_*.png" --salida comparacion/
```

En `comparacion/` quedan `comparacion.json` (todas las notas), `longitudes.csv` (cada longitud medida, con su zona), y por cada modelo `calibracion_<modelo>.json` y `plano_<modelo>.json`. Esos dos archivos se calculan otra vez con **todas** las fotos, incluidas las retenidas, que es lo que conviene usar después de elegir el modelo. Se leen con `cargar_modelo`:

```python
from calibracion_camara import cargar_modelo, PlanoReferencia
camara = cargar_modelo("comparacion/calibracion_ojo_de_pez.json")
plano = PlanoReferencia.cargar("comparacion/plano_ojo_de_pez.json")
xy_mm = plano.imagen_a_plano(camara, uv_px)       # de píxeles a milímetros sobre el plano
```

**Prueba con datos sintéticos.** `scripts/demo_modelos_lente.py` simula la Hikvision DS-2CD2143G2-I de 2.8 mm reducida a 960 × 540 px. Su ficha técnica da campos de visión de 103°, 55° y 122°, que cumple un ojo de pez con $k_1=-0.09$ y $f=1615$ px a resolución completa. El programa fabrica 28 fotos de calibración, una del plano visto con 40° de inclinación, 8 de prueba y 20 «reglas» de 50 mm:

```bash
python3 scripts/demo_modelos_lente.py --salida demo_lente
python3 scripts/comparar_modelos_lente.py "demo_lente/calibracion/*.png" --charuco 7x5 --lado-mm 32 \
        --marcador-mm 24 --plano demo_lente/plano/tablero_en_plano.png --prueba "demo_lente/plano/prueba_*.png" \
        --longitudes demo_lente/plano/longitudes.csv --modelos estandar,racional,ojo_de_pez,p1 --salida demo_lente/resultados
```

| Modelo | Parámetros | RMS calibración | RMS retenidas (orilla) | Sesgo longitud | Desv. longitud | Máx. \|e\| |
|---|---|---|---|---|---|---|
| estándar | 9 | 0.171 px | 0.204 px (0.295) | −0.30 mm | 0.30 mm | 1.45 mm |
| racional | 12 | 0.079 px | 0.085 px (0.111) | −0.03 mm | 0.06 mm | 0.34 mm |
| ojo de pez | 8 | 0.079 px | 0.085 px (0.110) | −0.03 mm | 0.06 mm | 0.34 mm |
| (P1), $k_1,k_2$ | 7 | 0.476 px | 0.681 px (1.008) | −0.80 mm | 0.90 mm | 4.60 mm |

Las longitudes son las de 1646 pares de esquinas, de 64 a 187 mm. El ojo de pez recupera la cámara verdadera ($f_x=576.8$ px contra 576.8; $k_1=-0.087$ contra $-0.09$) y queda recomendado: empata con el racional con menos parámetros. El estándar y, sobre todo, (P1) con dos coeficientes fallan en la orilla de la imagen. Con la cámara real, esta tabla es la que dice cuál usar.

### 3.9 Todo en uno desde el video: `scripts/calibrar_video.py`

Una sola orden hace todo el camino, desde el video del tablero hasta la tabla que dice qué modelo de lente usar:

```bash
python3 scripts/calibrar_video.py videosCalibracion/videoCalibracion3.mp4 --lado-mm 32 --marcador-mm 24 --salida resultados_video3
```

(En PowerShell, `py -3.12` en lugar de `python3`.) El tablero por defecto es el ChArUco de 7 × 5 casillas; `--lado-mm` y `--marcador-mm` se miden con calibrador en el tablero impreso. Se pueden dar varios videos, siempre que tengan el mismo tamaño de imagen, o una carpeta de fotos ya extraídas.

**Qué hace.**

1. **Fotogramas.** Revisa uno de cada `--paso` fotogramas (5 por defecto), busca el tablero y mide la nitidez en la zona del tablero. Descarta los movidos (nitidez menor que la mitad de la mediana) y elige hasta `--max-fotos` (40) de forma voraz: primero los de más esquinas y más nítidos, y solo si la vista se separa de todas las ya elegidas al menos `--separacion` (4 %) de la diagonal de la imagen. Así no quedan fotogramas casi repetidos, que no aportan información y harían parecer el examen más fácil de lo que es. Se guardan en `fotogramas/`.
2. **Detección.** Vuelve a leer `fotogramas/` y detecta el tablero; en `esquinas/` deja cada foto con las esquinas dibujadas, para revisarlas a ojo. Informa cuántas esquinas cayeron en el centro, en el medio y en la orilla de la imagen, y qué fracción de una malla de 8 × 6 celdas cubren.
3. **Validación cruzada en $K$ grupos** (`--grupos`, 5 por defecto). Las fotos se reparten de forma intercalada en $K$ grupos $G_1,\dots,G_K$. Para cada $k$ se calibra con las fotos fuera de $G_k$; con esa cámara fija, en cada foto de $G_k$ se estima solo la pose del tablero (6 incógnitas) y se miden los residuos $e_{ij}=\hat m_{ij}-m_{ij}$ de sus esquinas. Cada foto se examina una sola vez, y siempre con una cámara que no la vio. El error de validación es

$$
\mathrm{RMS}_{\mathrm{VC}}=\sqrt{\frac{1}{N}\sum_{k=1}^{K}\sum_{i\in G_k}\sum_{j}\lVert e_{ij}\rVert^2},
$$

con $N$ el total de esquinas examinadas.
4. **Modelos.** Lo anterior para cada modelo de `--modelos` (por defecto estándar, racional, ojo de pez y (P1)), más una calibración con todas las fotos, que es la que se guarda en `calibracion_<modelo>.json`.

**Qué reporta de cada modelo** (en pantalla y en `informe.txt`; todo también en `resumen.json`):

* RMS de calibración con todas las fotos («tarea»; no sirve para elegir).
* $\mathrm{RMS}_{\mathrm{VC}}$, su mediana, percentil 95 y máximo; el RMS de cada grupo con su media y desviación; el RMS por zona (centro, medio, orilla) y en diez anillos según la distancia al centro, con el **sesgo radial** medio (componente del residuo hacia afuera). Un sesgo radial que crece hacia la orilla es la firma de un modelo de distorsión que no alcanza.
* Los parámetros con todas las fotos y su media ± desviación entre los $K$ grupos. Una desviación grande (por ejemplo, $k_4$ del racional) indica parámetros mal determinados: el modelo tiene más libertad de la que los datos fijan.
* **Estabilidad del mapa de la lente.** Para una malla de píxeles se comparan los rayos que asignan la cámara de cada grupo y la de todas las fotos, después de ajustar la mejor homografía entre ambos (un cambio de $f_x,f_y,c_x,c_y$ o una rotación pequeña es una homografía, y la pose lo absorbe). Lo que queda, en px, es cuánto cambia la *forma* de la lente al cambiar las fotos; se separa entre celdas con esquinas y sin ellas (extrapolación).
* Campos de visión horizontal, vertical y diagonal, y la fracción de la imagen donde el modelo no se puede invertir (la distorsión «se dobla»): allí ese modelo no sirve para medir.

**Cómo elige.** El que tenga menor $\mathrm{RMS}_{\mathrm{VC}}$ es el mejor. Para cada otro modelo se calcula, foto por foto, la diferencia $d_i=\mathrm{RMS}_i^2(\text{otro})-\mathrm{RMS}_i^2(\text{mejor})$; si la media $\bar d$ no supera dos errores estándar, $2 s_d/\sqrt{n}$, los dos modelos no se distinguen con estos datos. Entre los que no se distinguen del mejor, se recomienda el de menos parámetros.

**Archivos.** `informe.txt`, `resumen.json`, `validacion_por_foto.csv` (RMS de cada foto examinada, por modelo y grupo), `parametros_por_grupo.csv`, `residuos_apartadas.csv` (cada residuo con su píxel y zona), `calibracion_<modelo>.json`, y, si está instalado matplotlib, `error_vs_distancia.png`, `residuos_en_imagen.png` y `cobertura.png`.

**Imagen en espejo.** Si la cámara entrega la imagen reflejada de izquierda a derecha (opción «espejo» de las cámaras IP), los marcadores ArUco se leen al revés y casi no se detectan. La detección ChArUco prueba también la imagen reflejada y usa la que dé más esquinas, y en ese caso refleja las coordenadas del tablero ($X\mapsto C\,\ell - X$): una cámara que refleja la imagen equivale a una cámara normal que mira el mundo reflejado. La calibración vale entonces para imágenes con el mismo espejo, y las distancias sobre el plano no cambian. El informe avisa cuando esto ocurre.

Este script no mide longitudes en milímetros sobre la cama; para eso está `comparar_modelos_lente.py` con `--plano` y `--prueba` (§3.8).

---

## 4. Pruebas y demostración

```bash
python3 -m pytest tests -q                 # 33 pruebas, unos 90 s
python3 scripts/demo_calibracion.py        # unos 15 s
```

La demostración calibra una cámara simulada con un tablero de ajedrez y con un ChArUco tapado en el centro, y compara con los valores verdaderos (§7.1).

---

## 5. El método: calibración como problema de optimización (P1)

### 5.1 Modelo de cámara

Un punto $M_j=(X_j,Y_j,0)$ del tablero, visto en la pose $(R_i,t_i)$ de la imagen $i$, con $R_i\in SO(3)$ de columnas $r_{i1},r_{i2},r_{i3}$ y $t_i\in\mathbb{R}^3$, está en el sistema de la cámara en $P_{ij}=X_j r_{i1}+Y_j r_{i2}+t_i$. Sus coordenadas normalizadas son $(x_{ij},y_{ij})=(P_{ij,1}/P_{ij,3},P_{ij,2}/P_{ij,3})$. La distorsión radial las multiplica por $D_{ij}=1+k_1\varrho_{ij}^2+k_2\varrho_{ij}^4$, con $\varrho_{ij}^2=x_{ij}^2+y_{ij}^2$, y el píxel predicho es

$$
\hat m_{ij}=\begin{pmatrix}u_0+D_{ij}(\alpha x_{ij}+\gamma y_{ij})\\ v_0+D_{ij}\beta y_{ij}\end{pmatrix}.
$$

Los intrínsecos son $a=(\alpha,\beta,\gamma,u_0,v_0)$: las focales en píxeles, el sesgo entre los ejes y el punto principal. La distorsión es $k=(k_1,k_2)$.

### 5.2 El problema

Sea $\mathcal J_i$ el conjunto de esquinas detectadas en la imagen $i$: con un tablero de ajedrez son todas, y con un ChArUco solo las visibles. Con $m_{ij}$ la esquina detectada, el problema (P1) es

$$
\min_{\theta}\ F(\theta)=\sum_{i=1}^{n}\sum_{j\in\mathcal J_i}\lVert m_{ij}-\hat m_{ij}(a,k,R_i,t_i)\rVert^2,\qquad \theta=(a,k,R_1,t_1,\dots,R_n,t_n)\in\mathbb{R}^{7+12n},
$$

sujeto a

* (R1) $R_i^\top R_i=I_3$ y (R2) $\det R_i>0$, es decir, $R_i\in SO(3)$;
* (R3) $e_3^\top P_{ij}\ge z_{\min}$ para todo $i,j$: cada punto está delante de la cámara;
* (R4) $a$ en la caja $[\alpha_{\min},\alpha_{\max}]\times[\beta_{\min},\beta_{\max}]\times[-\bar\gamma,\bar\gamma]\times[0,W]\times[0,H]$;
* (R5) $k\in[-\bar k,\bar k]^2$;
* (R6) $\lVert t_i\rVert\le t_{\max}$.

Si los errores de detección son independientes y gaussianos con la misma varianza, el minimizador de $F$ es el estimador de máxima verosimilitud.

### 5.3 Punto inicial: pasos 3 a 5 de Zhang

El problema no es convexo, así que el punto inicial importa. Se obtiene como en [Zhang (1998)](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/), §3:

1. **Esquinas** (`detectar_esquinas`, `detectar_charuco`); se detallan en §6.
2. **Homografías** (`estimar_homografia`): para cada imagen, la homografía $H_i$ del tablero a la imagen, calculada por DLT con coordenadas normalizadas ([Hartley y Zisserman, 2004](https://doi.org/10.1017/CBO9780511811685), §4.4) y refinada por Levenberg–Marquardt. Hacen falta al menos 4 esquinas no alineadas.
3. **Intrínsecos en forma cerrada** (`intrinsecos_forma_cerrada`): cada $H_i$ da dos ecuaciones lineales en los seis elementos de la matriz simétrica $B=A^{-\top}A^{-1}$, donde $A$ es la matriz de intrínsecos. Con $n\ge3$ imágenes, $B$ es el vector singular asociado al menor valor singular, y de $B$ se despejan los intrínsecos $a$ ([Zhang, 2000](https://doi.org/10.1109/34.888718), §3.1).
4. **Extrínsecos** (`extrinsecos_desde_homografia`): $r_1=\lambda A^{-1}h_1$, $r_2=\lambda A^{-1}h_2$, $r_3=r_1\times r_2$, $t=\lambda A^{-1}h_3$. Por el ruido, la matriz $Q=[r_1\ r_2\ r_3]$ no es exactamente una rotación, así que se sustituye por la rotación más cercana en norma de Frobenius, $R=U \mathrm{diag}(1,1,\det UV^\top) V^\top$, donde $Q=U\Sigma V^\top$ es su descomposición en valores singulares.
5. **Distorsión** (`distorsion_lineal`): con $a$ y las poses fijos, $\hat m$ es lineal en $(k_1,k_2)$, que se obtienen por mínimos cuadrados lineales.

### 5.4 Paso 6: Levenberg–Marquardt que respeta las restricciones

El método de Levenberg–Marquardt ([Levenberg, 1944](https://doi.org/10.1090/qam/10666); [Marquardt, 1963](https://doi.org/10.1137/0111030); [Moré, 1978](https://doi.org/10.1007/BFb0067700)) resuelve en cada iteración el sistema

$$
(J^\top J+\lambda S) \delta=-J^\top r,
$$

donde $r$ es el vector de residuos $m_{ij}-\hat m_{ij}$, $J$ su jacobiano, $\lambda>0$ el amortiguamiento y $S$ una matriz diagonal de escala. Escrito sobre $\mathbb{R}^{7+12n}$, el paso $\theta+\delta$ no respeta ninguna restricción. La implementación (`optimizacion.levenberg_marquardt`) las trata así.

**(R1) y (R2): retracción en $SO(3)$.** El paso no se suma a las rotaciones. Para cada imagen, el paso tiene tres componentes de rotación $w_i\in\mathbb{R}^3$, y la rotación se actualiza como $R_i\leftarrow\exp([w_i]_\times)R_i$, donde $[w]_\times$ es la matriz antisimétrica con $[w]_\times v=w\times v$. La exponencial se calcula con la fórmula de Rodrigues: si $\phi=\lVert w\rVert>0$,

$$
\exp([w]_\times)=I+\frac{\sin\phi}{\phi}[w]_\times+\frac{1-\cos\phi}{\phi^2}[w]_\times^2 .
$$

> **Proposición.** Si $S\in\mathbb{R}^{3\times3}$ es antisimétrica ($S^\top=-S$) y $R\in SO(3)$, entonces $\exp(S)R\in SO(3)$.
>
> *Demostración.* Como $S$ y $-S$ conmutan, $\exp(S)^\top\exp(S)=\exp(S^\top)\exp(S)=\exp(-S)\exp(S)=\exp(0)=I$. Por la fórmula de Jacobi, $\det\exp(S)=e^{\mathrm{tr} S}=e^0=1$, porque la diagonal de una matriz antisimétrica es nula. Así $\exp(S)\in SO(3)$, y como $SO(3)$ es un grupo, el producto $\exp(S)R$ también lo es. ∎

Por tanto, si $R_i^{(0)}$ es una rotación, (R1) y (R2) se cumplen en todas las iteraciones, salvo por el redondeo. Esta forma de moverse sobre un conjunto curvo es una **retracción** en el sentido de [Absil, Mahony y Sepulchre (2008)](https://doi.org/10.1515/9781400830244), §4.1. El jacobiano respecto a $w_i$ en $w_i=0$ es analítico: como $[w]_\times v=-[v]_\times w$, la derivada de $\exp([w]_\times)R\tilde M$ en $w=0$ es $-[R\tilde M]_\times$. El problema queda con $7+6n$ variables libres en vez de $7+12n$.

**(R4) y (R5): cotas de caja.** Los intrínsecos y la distorsión se actualizan sumando el paso, así que la cota $\ell\le a+\delta_a\le u$ es una cota sobre el paso, $\ell-a\le\delta_a\le u-a$. El subproblema con cotas se resuelve de forma aproximada por conjunto activo: se resuelve el sistema sin cotas, las variables que se salen se fijan en su cota y se repite con las restantes.

**(R3) y (R6): prueba de factibilidad.** Si el candidato viola alguna, se rechaza y se multiplica $\lambda$ por $\nu\ge2$. Esto basta para no salir nunca del conjunto factible. *Hipótesis:* el iterado actual cumple (R3) y (R6) con desigualdad estricta. Cuando $\lambda\to\infty$, el paso $\delta(\lambda)$ tiende a cero, porque $\lVert\delta(\lambda)\rVert\le\lVert J^\top r\rVert/(\lambda\min_k S_{kk})$. La retracción es continua y vale el iterado actual en $\delta=0$, y las funciones de (R3) y (R6) son continuas. Una desigualdad estricta se conserva en un entorno, así que existe $\bar\lambda$ tal que para todo $\lambda\ge\bar\lambda$ el candidato es factible. Como $\lambda$ crece geométricamente con cada rechazo, ese valor se alcanza en un número finito de rechazos.

**Detalles del método.** $S$ es la diagonal de $J^\top J$, tomada como el máximo de todas las anteriores (Moré, 1978). Un paso se acepta si el cociente de ganancia $\rho$ (el descenso real de $F$ dividido entre el que predice el modelo cuadrático) es positivo, y entonces $\lambda\leftarrow\lambda\max\{1/3,1-(2\rho-1)^3\}$, que es la regla de Nielsen ([Madsen, Nielsen y Tingleff, 2004](https://www2.imm.dtu.dk/pubdb/pubs/3215-full.html), §3.2). El método se detiene cuando el gradiente proyectado (sin las componentes que empujan contra una cota activa) es despreciable o cuando el descenso que predice el modelo es menor que $10^{-12}F$.

**Pérdida robusta.** Si alguna esquina está mal detectada, la hipótesis gaussiana falla y el cuadrado le da demasiado peso. Con `--huber c`, cada punto contribuye $\rho_c(s_{ij})$, con $s_{ij}=\lVert m_{ij}-\hat m_{ij}\rVert$, $\rho_c(s)=s^2$ si $s\le c$ y $\rho_c(s)=2cs-c^2$ si $s>c$. Se minimiza por mínimos cuadrados reponderados con pesos $\min\{1,c/s_{ij}\}$.

**Imágenes malas.** Tras un primer ajuste, se descartan las imágenes cuyo RMS supera $\max\{3\cdot\mathrm{mediana},1\}$ px, siempre que queden al menos tres, y se vuelve a ajustar.

### 5.5 Incertidumbre y diagnóstico

*Hipótesis:* el modelo es correcto, los errores de detección son independientes con distribución $\mathcal N(0,\sigma^2 I_2)$ y $J$ tiene rango completo en la solución $\hat\theta$. Entonces, a primer orden, la covarianza del estimador es

$$
\mathrm{Cov}(\hat\theta)\approx\hat\sigma^2(J^\top J)^{-1},\qquad \hat\sigma^2=\frac{F(\hat\theta)}{N-p},
$$

donde $N$ es el número de residuos (dos por esquina) y $p=7+6n$ el de parámetros libres. El error estándar de cada parámetro es la raíz del elemento diagonal correspondiente. El resumen lo muestra junto con el estado de cada restricción y con estos avisos:

* orientaciones del tablero que difieren menos de 10° (con ellas $B$ queda mal determinada);
* poca cobertura de la imagen;
* $k_2$ no significativo;
* focal mal determinada;
* número de condición de $J^\top J$ mayor que $10^7$;
* RMS mayor que 1 px.

Algunos avisos invalidan la calibración: orientaciones demasiado parecidas, focal mal determinada, problema mal condicionado, RMS alto, forma cerrada de Zhang fallida o convergencia no confirmada. Si aparece alguno, `ResultadoCalibracion.fiable` es falso, se guarda así en el archivo, `calibrar_camara.py` termina con el código de salida 2 y `cargar_camara` vuelve a avisar al cargarla. Los demás avisos (poca cobertura, $k_2$ no significativo) son advertencias que no impiden usarla.

### 5.6 Comprobación independiente: (P1) literal con SLSQP

`p1_literal.resolver_p1_literal` escribe el problema exactamente como en §5.2:

* las rotaciones, como nueve números libres;
* (R1), como seis igualdades por imagen;
* (R2), como desigualdad, con el gradiente del determinante (la matriz de cofactores);
* (R3) y (R6), como desigualdades;
* (R4) y (R5), como cotas.

Lo resuelve con SLSQP, un método de programación cuadrática secuencial ([Kraft, 1988](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html); [Nocedal y Wright, 2006](https://doi.org/10.1007/978-0-387-40065-5), cap. 18), con gradientes analíticos. Llega al mismo óptimo que el Levenberg–Marquardt (§7.1), pero con muchas más iteraciones y unas 40 veces más tiempo. Que dos métodos tan distintos coincidan es una buena señal de que ambos están bien implementados, y la diferencia de coste muestra por qué conviene tratar (R1) y (R2) con la retracción.

### 5.7 Pose de un plano

Con la cámara calibrada, `estimar_pose` resuelve (P1) con los intrínsecos y la distorsión fijos y una sola imagen, es decir, seis incógnitas $(R,t)$. Así obtiene la pose del plano del tablero apoyado sobre la superficie de trabajo. Un punto $(X,Y)$ de ese plano, en milímetros, está en el sistema de la cámara en $P=Xr_1+Yr_2+t$. La aplicación $(X,Y,1)\mapsto P$ es lineal, de matriz $G=[r_1\ r_2\ t]$, así que el paso de la imagen sin distorsión al plano es la homografía $(AG)^{-1}$. Con eso, `PlanoReferencia.imagen_a_plano` lleva píxeles de la imagen real a milímetros sobre el plano: primero quita la distorsión y después aplica $(AG)^{-1}$.

---

## 6. Detección del tablero

### 6.1 Tablero de ajedrez

`detectar_esquinas` trabaja en dos etapas, para no gastar segundos en las imágenes sin tablero:

1. **Búsqueda rápida.** Se reduce la imagen a un lado mayor de unos 960 px y se busca el tablero con el detector por sectores de OpenCV (`findChessboardCornersSB`) sin búsqueda exhaustiva. Se prueba en tres versiones de la imagen: tal cual, con el contraste igualado por zonas (CLAHE) y suavizada con un gaussiano, para borrar los bloques de la compresión de video. Si ninguna funciona, se prueba el detector clásico, y si tampoco encuentra el tablero completo, la imagen se descarta.
2. **Precisión a tamaño completo.** Se aplica el detector por sectores con `CALIB_CB_ACCURACY` a la versión que funcionó. Si a tamaño completo falla, se refinan con `cornerSubPix` las esquinas halladas en la copia reducida, llevadas a coordenadas originales con $x=(x'+1/2)/f-1/2$, donde $x'$ es la coordenada en la copia, $f$ el factor de reducción, y el píxel $j$ ocupa $[j-1/2,j+1/2]$.

Una imagen 1920×1080 sin tablero se descarta en unos 0.2 s; con búsqueda exhaustiva a tamaño completo tardaba unos 5 s.

Un tablero de ajedrez solo sirve si se ven **todas** sus esquinas interiores. Las casillas son todas iguales, así que, si falta un trozo, no hay forma de saber qué esquina es cuál. Con 9 × 6 esquinas interiores, $9+6$ es impar, así que el patrón no es simétrico bajo un giro de 180° y su origen queda bien definido.

### 6.2 Tablero ChArUco

Un tablero ChArUco de $C\times F$ casillas tiene $(C-1)(F-1)$ esquinas interiores y un marcador ArUco en cada casilla blanca, cada uno con un código distinto del diccionario `DICT_4X4_50`. `detectar_charuco` usa el detector ChArUco de OpenCV:

1. Detecta los marcadores y lee sus códigos.
2. Con la posición conocida de cada marcador en el tablero, interpola dónde deben estar las esquinas vecinas y las refina con precisión subpíxel.
3. Cada esquina queda identificada por los marcadores que la rodean, así que su coordenada $M_j$ en el tablero se conoce aunque el resto del tablero no se vea.

Se prueba la imagen tal cual, con CLAHE y ampliada al doble, y se elige la versión que da más esquinas.

**Esquinas junto a un objeto que tapa.** OpenCV acepta por defecto una esquina solo si ve los **dos** marcadores vecinos (`minMarkers = 2`). Junto a una mano o una boquilla, casi todas las esquinas tienen uno tapado: en una foto real con un puño sobre el tablero, de 7 marcadores visibles salían solo 4 esquinas. Por eso aquí se usa `minMarkers = 1`. Eso, por sí solo, deja pasar esquinas mal ubicadas, porque el refinamiento subpíxel se desplaza hacia el borde de lo que tapa: en una simulación con media imagen tapada, el error subió de 0.3 a 1.4 px. Para evitarlo, cada esquina pasa además una **prueba de esquina limpia** (`_es_esquina_limpia`):

* Sea $s$ el lado de la casilla en la imagen, estimado como la mediana de la distancia de cada esquina a su vecina más cercana.
* Se leen las intensidades en $72$ puntos de dos circunferencias centradas en la esquina, de radios $0.08s$ y $0.14s$. Los radios son menores que $0.177s$, que es la distancia del vértice de la casilla al marcador interior ($0.125\sqrt2 s$ con un marcador de $0.75s$), para no entrar en el código.
* Se umbraliza cada circunferencia en el punto medio entre los percentiles 10 y 90, y se exige un contraste de al menos 25 niveles de gris.
* En una esquina limpia cada circunferencia cruza **cuatro arcos** que alternan claro y oscuro, de amplitud entre 40° y 140° (no exactamente 90° por la perspectiva). Si algo tapa parte de la esquina o el borde de la imagen la corta, el número de alternancias o sus amplitudes no cumplen esto, y la esquina se descarta.

Con estas reglas, la foto del puño da 11 esquinas correctas, y en la simulación con media imagen tapada el error vuelve a quedar por debajo de 0.5 px. Una imagen se usa si conserva al menos 8 esquinas no alineadas: el segundo valor singular de las coordenadas centradas $M_j-\bar M$ debe ser al menos $0.15$ veces el primero, porque con puntos casi alineados la homografía no queda determinada.

---

## 7. Resultados

### 7.1 Imágenes sintéticas (`scripts/demo_calibracion.py`)

Cámara simulada de 960 × 720 px, con desenfoque, ruido e iluminación desigual. Primero, 12 fotos de un tablero de ajedrez de 9 × 6 esquinas:

| Parámetro | Verdadero | Estimado ± error estándar | OpenCV | (P1) literal (SLSQP) |
|---|---|---|---|---|
| α (px) | 992.000 | 992.280 ± 0.234 | 992.292 | 992.280 |
| β (px) | 989.000 | 989.259 ± 0.226 | 989.273 | 989.259 |
| γ (px) | 0 | −0.016 ± 0.052 | 0 (fijo) | −0.016 |
| u0 (px) | 487.000 | 487.034 ± 0.185 | 487.052 | 487.034 |
| v0 (px) | 352.000 | 352.134 ± 0.193 | 352.110 | 352.134 |
| k1 | −0.1200 | −0.1206 ± 0.0007 | −0.1207 | −0.1206 |
| k2 | 0.0500 | 0.0526 ± 0.0032 | 0.0527 | 0.0526 |
| RMS (px) | | 0.0553 | 0.0553 | |

Las diferencias con el valor verdadero son del orden de uno o dos errores estándar, como debe ocurrir si los errores estándar están bien calculados. Los tres métodos llegan al mismo óptimo.

Con 14 fotos de un ChArUco de 7 × 5 casillas y un círculo tapando el centro de cada imagen, el tablero se detecta en las 14. El RMS es de 0.11 px y los errores son del orden de uno o dos errores estándar, por ejemplo $\alpha=991.6\pm1.3$ frente a 992 px. Los errores estándar son mayores que con el tablero completo, porque cada foto aporta menos esquinas y ninguna del centro.

### 7.2 Cámara de un celular, tablero ChArUco

Video vertical de 1080 × 1920 px, con el ChArUco de 7 × 5 casillas de 32 mm sostenido a mano y a veces tapado en parte por la mano o por un objeto. Se extrajeron 48 fotogramas y el tablero se detectó en 40.

| Parámetro | Estimado ± error estándar |
|---|---|
| α (px) | 1908.43 ± 2.39 |
| β (px) | 1908.92 ± 2.29 |
| γ (px) | 0 (fijo, `--sin-gamma`) |
| u0 (px) | 555.52 ± 1.11 |
| v0 (px) | 954.92 ± 1.59 |
| k1 | 0.1252 ± 0.0036 |
| k2 | −0.1548 ± 0.0116 |
| RMS (px) | 0.342, con el RMS por imagen entre 0.12 y 0.70 |

El resultado es **fiable**, sin avisos, y es coherente con lo que se sabe de la cámara:

* **Píxeles cuadrados.** $\alpha$ y $\beta$ difieren en 0.5 px, menos que su error estándar, sin que se forzaran iguales.
* **Centro óptico centrado.** $(u_0,v_0)$ está a pocos píxeles del centro de la imagen, (540, 960).
* **Campo de visión típico de un celular.** Los ángulos son $2\arctan(540/1908)\approx 32^\circ$ en horizontal y $2\arctan(960/1908)\approx 53^\circ$ en vertical.

---

## 8. Limitaciones

* **Modelo de distorsión.** El modelo de (P1) tiene solo distorsión radial con dos coeficientes, sin distorsión tangencial. Para lentes de gran angular muy marcados se queda corto en las esquinas de la imagen; eso se nota en un RMS por imagen mayor en las fotos con el tablero cerca de los bordes. Para esos lentes están los modelos racional y de ojo de pez de §3.8.
* **El examen no detecta un tablero mal medido.** La prueba de longitud conocida con el mismo tablero hereda su escala: si `--lado-mm` está mal, las longitudes reales también lo están. Por eso el lado se mide con calibrador, y conviene agregar al menos una longitud medida aparte (regla o calibrador) en el CSV de `--longitudes`.
* **Errores estándar.** Miden la incertidumbre por el ruido de detección, no los errores sistemáticos. No incluyen un tablero curvado, un `--lado-mm` mal medido ni una cámara que cambia entre fotos, que son los errores que más pesan en la práctica.
* **Imágenes derivadas.** La calibración vale solo para las imágenes tal como se tomaron: misma resolución, mismo enfoque y mismo recorte. Si después se mide sobre imágenes escaladas o recortadas de otra forma, hay que ajustar los intrínsecos o calibrar de nuevo.

---

## Referencias

* Absil, P.-A., Mahony, R. y Sepulchre, R. (2008). *Optimization Algorithms on Matrix Manifolds*. Princeton University Press. https://doi.org/10.1515/9781400830244
* Garrido-Jurado, S., Muñoz-Salinas, R., Madrid-Cuevas, F. J. y Marín-Jiménez, M. J. (2014). Automatic generation and detection of highly reliable fiducial markers under occlusion. *Pattern Recognition*, 47(6), 2280–2292. https://doi.org/10.1016/j.patcog.2014.01.005
* Hartley, R. y Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*, 2.ª ed. Cambridge University Press. https://doi.org/10.1017/CBO9780511811685
* Kraft, D. (1988). *A software package for sequential quadratic programming*. Informe DFVLR-FB 88-28. Implementación usada: [SciPy, método SLSQP](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html).
* Levenberg, K. (1944). A method for the solution of certain non-linear problems in least squares. *Quarterly of Applied Mathematics*, 2(2), 164–168. https://doi.org/10.1090/qam/10666
* Madsen, K., Nielsen, H. B. y Tingleff, O. (2004). *Methods for Non-Linear Least Squares Problems*, 2.ª ed. IMM, Universidad Técnica de Dinamarca. https://www2.imm.dtu.dk/pubdb/pubs/3215-full.html
* Marquardt, D. W. (1963). An algorithm for least-squares estimation of nonlinear parameters. *Journal of the SIAM*, 11(2), 431–441. https://doi.org/10.1137/0111030
* Moré, J. J. (1978). The Levenberg–Marquardt algorithm: implementation and theory. *Numerical Analysis*, LNM 630, 105–116. https://doi.org/10.1007/BFb0067700
* Nocedal, J. y Wright, S. J. (2006). *Numerical Optimization*, 2.ª ed. Springer. https://doi.org/10.1007/978-0-387-40065-5
* OpenCV. *Detection of ChArUco Boards* y *Camera calibration with OpenCV*. https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html
* Zhang, Z. (1998, revisado en 2008). *A flexible new technique for camera calibration*. Informe técnico MSR-TR-98-71, Microsoft Research. https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/
* Zhang, Z. (2000). A flexible new technique for camera calibration. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 22(11), 1330–1334. https://doi.org/10.1109/34.888718
