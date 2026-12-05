# Calibración de cámara (ojo de pez)

`calibracion_camara` calibra una cámara gran angular con lente de **ojo de pez** a partir de un video de un tablero **ChArUco**, dice qué tan buena quedó la calibración con fotos que el ajuste no vio, y con ella convierte píxeles en **milímetros** sobre un plano de trabajo (la cama de la impresora o una capa).

Está pensado para la cámara Hikvision DS-2CD2143G2-I (2.8 mm) montada en el cabezal de una impresora 3D de concreto, pero sirve para cualquier cámara con lente gran angular o de ojo de pez.

---

## 1. Estructura

```
CalibracionDeCamara/
├── calibracion_camara/        el paquete de Python
│   ├── camara.py              modelo de la cámara: proyección, inversa, campos de visión, archivo
│   ├── tablero.py             tablero ChArUco: definición, detección (tapado, en espejo) y PDF
│   ├── fotogramas.py          elección de fotogramas de un video y detección en una carpeta
│   ├── calibracion.py         ajuste de la cámara y pose del tablero con la cámara fija
│   ├── validacion.py          validación cruzada y error de longitudes sobre el plano
│   ├── plano.py               plano de trabajo y paso de píxeles a milímetros
│   ├── rectificacion.py       quitar el efecto de ojo de pez (imagen de una cámara ideal)
│   └── graficas.py            gráficas del informe (matplotlib)
├── scripts/
│   ├── generar_tablero.py     1. tablero ChArUco en PDF a tamaño real
│   ├── calibrar.py            2. video → calibración + validación cruzada + informe
│   ├── plano_trabajo.py       3. foto del tablero sobre la cama → plano de trabajo en mm
│   └── rectificar.py          foto o video → imagen sin ojo de pez + prueba de rectitud
├── tableros/                  tableros listos para imprimir
├── tests/                     pruebas automáticas con fotos sintéticas (pytest)
├── pyproject.toml, requirements.txt
└── README.md, README.pdf, LICENSE
```

---

## 2. Instalación

Hace falta Python 3.9 o posterior. En Windows (PowerShell), desde la carpeta del repositorio:

```powershell
py -3.12 -m pip install -r requirements.txt
```

Instala NumPy, OpenCV (4.7 o posterior), matplotlib (gráficas y PDF) y pytest (pruebas). Para usar el paquete desde otro proyecto sin copiar archivos:

```powershell
py -3.12 -m pip install -e .
```

(`-e` instala el paquete «en modo editable»: Python lo lee directamente de esta carpeta, así que un `git pull` lo actualiza.)

Todas las órdenes de abajo se escriben **en una sola línea** y se ejecutan desde la carpeta del repositorio. Cada script explica sus opciones con `--help`.

---

## 3. Uso paso a paso

### 3.1 Imprimir el tablero

Los PDF de `tableros/` ya están listos. Para otro tamaño:

```powershell
py -3.12 scripts/generar_tablero.py --tablero 7x5 --lado-mm 32 --marcador-mm 24 --pagina carta --salida tableros/charuco_7x5_32mm_carta.pdf
```

* Imprima a escala 100 %, **sin** «ajustar a la página», y compruebe con una regla la barra de 100 mm.
* Pegue el tablero sobre algo rígido y plano (vidrio, MDF).
* Mida con calibrador el lado de una casilla y el de un marcador: esas medidas, no las nominales, son las que se dan al calibrar. Un error de 1 % en el lado de la casilla da un error de 1 % en todas las medidas en milímetros.

### 3.2 Grabar el video

Con la cámara en su resolución de trabajo, grabe uno o varios videos moviendo el tablero despacio:

* que pase por **toda** la imagen, también por las orillas y las esquinas, que es donde más se nota la distorsión;
* inclinado en distintas direcciones (hasta unos 45°) y a distintas distancias;
* sin prisa, para que los fotogramas no salgan movidos.

No importa que la boquilla u otra cosa tape parte del tablero: solo se usan las esquinas que se ven completas.

### 3.3 Calibrar

```powershell
py -3.12 scripts/calibrar.py videosCalibracion/video1.mp4 videosCalibracion/video2.mp4 --lado-mm 32 --marcador-mm 24 --salida resultados
```

Si ya tiene una carpeta de fotos, póngala en lugar de los videos (`fotosCalibracion`). El script:

1. elige del video fotogramas nítidos y distintos entre sí (`resultados/fotogramas/`);
2. detecta el tablero en cada uno y guarda una copia con las esquinas marcadas (`resultados/esquinas/`): revíselas;
3. calibra con todas las fotos (`resultados/calibracion.json`);
4. hace la **validación cruzada** (§5) y escribe el informe.

Archivos de `resultados/`:

| Archivo | Contenido |
|---|---|
| `calibracion.json` | La cámara (`fx, fy, cx, cy, k1..k4`, tamaño de imagen), campos de visión, pose del tablero en cada foto, tablero usado y si la imagen está en espejo. Es lo que leen los demás programas. |
| `informe.txt` | Lo mismo que se ve en pantalla. |
| `resumen.json` | Todos los números del informe. |
| `validacion_por_foto.csv` | Error de cada foto cuando estuvo apartada. |
| `residuos.csv` | Error de cada esquina en fotos apartadas: posición `u, v`, residuo `du, dv`, zona. |
| `error_vs_distancia.png`, `residuos_en_imagen.png`, `cobertura.png` | Gráficas (§5). |

### 3.4 Ubicar el plano de trabajo y medir en milímetros

Con la cámara ya en su lugar de trabajo, tome una foto del tablero apoyado sobre la cama (`plano/tablero_en_cama.png`) y, si quiere probar la medida, otras fotos con el tablero movido y girado sobre la misma cama (`plano/prueba_1.png`, …):

```powershell
py -3.12 scripts/plano_trabajo.py resultados/calibracion.json plano/tablero_en_cama.png --prueba "plano/prueba_*.png" --salida resultados/plano.json
```

Da la distancia de la cámara al plano, la inclinación del eje óptico, los milímetros por píxel en el centro y, con `--prueba`, el error al medir distancias conocidas entre esquinas del tablero. `--altura-mm` desplaza el plano hacia la cámara (por ejemplo, a la altura de una capa). `--longitudes medidas.csv` compara además objetos medidos a mano (columnas `imagen,u1,v1,u2,v2,mm`).

### 3.5 Rectificar: quitar el efecto de ojo de pez

```powershell
py -3.12 scripts/rectificar.py resultados/calibracion.json resultados/fotogramas --salida rectificadas
```

(En lugar de la carpeta puede ir una foto o un video; con un video se escribe el video rectificado.) La imagen **rectificada** es la que habría tomado una cámara ideal sin distorsión, con el mismo centro óptico y la misma orientación: las rectas del mundo salen rectas. Para cada píxel de la imagen nueva se calcula su rayo con la cámara ideal, ese rayo se proyecta con la cámara de ojo de pez calibrada y se toma el color de la foto original en ese punto.

Una cámara ideal no ve rayos de 90° o más y cerca de ese ángulo estira la imagen, así que hay que elegir: `--balance 0` (por defecto) recorta las esquinas y no deja zonas negras; `--balance 1` conserva todo lo que vio la cámara, con zonas negras y el centro más pequeño. Los píxeles de la imagen rectificada son cuadrados.

**Prueba de rectitud.** Es la demostración de que la calibración es buena. Las esquinas de una fila (o columna) del tablero están sobre una recta del mundo. En cada foto con tablero se ajusta una recta a cada fila y columna y se mide cuánto se apartan de ella las esquinas, en la foto original y en la rectificada (donde el tablero se vuelve a detectar). En `rectificadas/comparacion/` se ven lado a lado: en verde las esquinas unidas en orden, en rojo la recta de la primera a la última. Con los fotogramas de la Hikvision, el desvío baja de 0.49 px (mediana; hasta 1.04 px) en la original a **0.18 px** (hasta 0.29 px) en la rectificada, que es el tamaño del error de detección de las esquinas.

**Para medir no hace falta rectificar:** `PlanoTrabajo.imagen_a_plano` ya usa el modelo exacto sobre la foto original, y rectificar antes solo agrega una interpolación.

### 3.6 Usarlo desde Python

```python
import cv2
from calibracion_camara import cargar_camara, PlanoTrabajo

cam = cargar_camara("resultados/calibracion.json")
plano = PlanoTrabajo.cargar("resultados/plano.json")

xy_mm = plano.imagen_a_plano(cam, [[320, 240], [400, 250]])     # píxeles -> mm sobre la cama
ancho_mm = ((xy_mm[0] - xy_mm[1]) ** 2).sum() ** 0.5
```

`cam.pixeles_a_normalizadas(uv)` da el rayo de cada píxel, `cam.proyectar(R, t, M)` lleva puntos del mundo a la imagen y `cam.campos_de_vision()` da los ángulos de visión.

---

## 4. El modelo de la cámara

**Notación.** Un punto $P=(X,Y,Z)$ está dado en el sistema de la cámara: origen en el centro óptico, eje $Z$ a lo largo del eje óptico hacia delante, $X$ hacia la derecha y $Y$ hacia abajo en la imagen; $Z>0$ para los puntos que la cámara ve.

**Proyección (Kannala–Brandt, parte radial simétrica).** Es el modelo de `cv2.fisheye` y el de `cameraIntrinsicsKB` de MATLAB:

1. Coordenadas normalizadas de una cámara estenopeica ideal y su radio:

$$
x = \frac{X}{Z}, \qquad y = \frac{Y}{Z}, \qquad r = \sqrt{x^2 + y^2}.
$$

2. Ángulo del rayo con el eje óptico, $\theta = \arctan r \in [0, \pi/2)$.

3. Distorsión: un polinomio impar en el ángulo, con cuatro coeficientes $k_1,\dots,k_4$,

$$
\theta_d = \theta \left(1 + k_1 \theta^2 + k_2 \theta^4 + k_3 \theta^6 + k_4 \theta^8\right).
$$

4. El punto se lleva en la misma dirección a la distancia $\theta_d$ del centro, y de ahí a píxeles:

$$
x_d = \frac{\theta_d}{r}\, x, \qquad y_d = \frac{\theta_d}{r}\, y, \qquad u = f_x x_d + c_x, \qquad v = f_y y_d + c_y .
$$

Los ocho parámetros son $f_x, f_y$ (distancias focales en píxeles en cada eje), $(c_x, c_y)$ (punto principal: el píxel por donde pasa el eje óptico; el centro del píxel $j$ está en $j$) y $k_1,\dots,k_4$.

**Por qué este modelo.** El modelo clásico de distorsión (Brown–Conrady) es un polinomio en $r=\tan\theta$, que crece sin límite cuando el rayo se inclina: en las orillas de un lente gran angular hacen falta muchos términos y el polinomio se vuelve inestable. Aquí el polinomio actúa sobre el ángulo $\theta$, que es acotado, y con $k_i=0$ da la proyección equidistante $\theta_d=\theta$, que ya es casi la de un ojo de pez real. En los videos de la Hikvision este modelo dio el menor error en fotos no vistas de los modelos probados (la comparación quedó en la rama `respaldo-cuatro-modelos`).

**Inversa (de píxel a rayo).** Como la distorsión es radial, basta resolver la ecuación escalar $\theta_d(\theta)=\rho$, con $\rho=\sqrt{x_d^2+y_d^2}$, por el método de Newton y tomar $r=\tan\theta$. La solución es única en el intervalo $[0,\theta_{\max}]$, donde $\theta_{\max}$ es el mayor ángulo (menor que $90^\circ$) hasta el que $\theta_d$ es estrictamente creciente; más allá, dos rayos distintos irían al mismo píxel. Fuera de ese intervalo la inversa devuelve `nan`.

**Imágenes con píxeles no cuadrados.** El subflujo de 640 × 480 de la Hikvision comprime un sensor 16:9 a 4:3, así que $f_y \approx 1.33\, f_x$. El modelo lo admite porque $f_x$ y $f_y$ son independientes.

---

## 5. Calibración y validación

### 5.1 El ajuste

Con $n$ fotos, en la foto $i$ se ven las esquinas $M_{ij}$ del tablero (en mm, sobre su plano) en los píxeles $m_{ij}$. Se buscan los ocho parámetros de la cámara y la pose $(R_i, t_i)$ del tablero en cada foto ($R_i$ rotación, $t_i$ traslación) que minimizan el error de reproyección

$$
F = \sum_{i=1}^{n} \sum_{j} \left\lVert m_{ij} - \pi\left(f_x, f_y, c_x, c_y, k;\ R_i M_{ij} + t_i\right) \right\rVert^2,
$$

donde $\pi$ es la proyección de §4. Si el error de detección de cada esquina es gaussiano, independiente y de igual varianza en ambos ejes, el mínimo de $F$ es el estimador de máxima verosimilitud. Lo resuelve `cv2.fisheye.calibrate` (Levenberg–Marquardt). Alrededor, `calibrar` descarta y vuelve a ajustar: (a) las fotos que dejan el problema mal condicionado, y (b) las fotos cuyo error es más de 3 veces la mediana (y más de 1 px), que suelen ser fotos movidas o con reflejos.

El **RMS de reproyección** es $\sqrt{F/N}$, con $N$ el número de esquinas: la distancia típica, en píxeles, entre donde se vio cada esquina y donde el modelo dice que debería estar.

### 5.2 La validación cruzada

El RMS de §5.1 se calcula con las mismas fotos con las que se ajustó: es una nota de tarea, no de examen, y siempre sale optimista. La **validación cruzada en K grupos** (por defecto K = 5) lo corrige:

1. Las fotos se reparten en K grupos intercalados (la foto $i$ va al grupo $i \bmod K$).
2. Por turnos, un grupo queda fuera: se calibra con los otros K−1.
3. Con esa cámara fija, en cada foto apartada se estima solo la pose del tablero (6 incógnitas) y se mide el error de reproyección.

Cada foto se examina una vez, siempre con una cámara que no la vio. El informe da:

* **error en fotos apartadas**: RMS, mediana, percentil 95 y máximo. Es la cifra que importa; con un buen video debe quedar por debajo de 0.5 px;
* **por zona** (centro, medio, orilla de la imagen) y **por distancia al centro**, con el **sesgo radial**: el promedio de la componente del error hacia afuera. Si el sesgo crece de forma sistemática hacia la orilla, el modelo no sigue bien la lente allí;
* **parámetros por grupo**, media ± desviación: un parámetro que cambia mucho entre grupos está mal determinado por los datos;
* **estabilidad de la lente**: cuánto cambia, en píxeles, la forma de la lente entre la cámara de cada grupo y la de todas las fotos, sin contar lo que cualquier cambio de pose absorbe. Se da aparte donde hubo esquinas y donde no; donde no, el modelo extrapola.

### 5.3 La prueba de longitud sobre el plano

`plano_trabajo.py --prueba` es la prueba más parecida al uso real. La foto del tablero sobre la cama fija la pose del plano; en las fotos de prueba cada esquina se lleva de píxeles a milímetros sobre ese plano y la distancia entre cada par de esquinas (separadas al menos dos casillas) se compara con la real. Se informan el **sesgo** (el promedio del error: distinto de cero si se mide sistemáticamente de más o de menos, típico de un lado de casilla mal medido) y la **desviación** (la precisión).

---

## 6. Imagen en espejo

La Hikvision entrega la imagen reflejada de izquierda a derecha (opción «Espejo» o *Mirror* de la cámara). Así los marcadores ArUco se leen al revés y casi no se detectan. `detectar` prueba también la imagen reflejada y usa la que dé más esquinas; los píxeles se devuelven siempre en la imagen original, y la coordenada $X$ del tablero se refleja, $X \mapsto (\text{casillas}_x \cdot \text{lado}) - X$.

La razón: una cámara que refleja la imagen equivale a una cámara normal que mira el mundo reflejado, donde el tablero también está reflejado. La calibración describe esa cámara equivalente (en particular, $c_x$ queda reflejado). Las distancias sobre un plano no cambian con la reflexión, así que **las medidas en milímetros son correctas**. La calibración vale solo para imágenes con el mismo espejo: si se cambia la opción en la cámara, hay que calibrar otra vez. El informe avisa cuando detecta el espejo.

---

## 7. Resultado con la Hikvision

Subflujo de 640 × 480, tres videos, 60 fotogramas, tablero ChArUco de 7 × 5 casillas de 32 mm:

| | |
|---|---|
| RMS de reproyección (todas las fotos) | 0.407 px |
| **Error en fotos apartadas (validación cruzada, 5 grupos)** | **RMS 0.428 px**, mediana 0.29 px, 95 % 0.82 px |
| Por zona: centro / medio / orilla | 0.40 / 0.41 / 0.62 px |
| $f_x$, $f_y$ | 370.8 ± 1.6 px, 491.9 ± 2.3 px |
| $(c_x, c_y)$ | (319.4, 229.0) px |
| Campos de visión horizontal / vertical / diagonal | 98.9° / 55.9° / 114.3° |
| Cobertura de la imagen | 50 % de las celdas de 8 × 6 |

El sesgo radial es nulo en todos los anillos (menos de 0.03 px), así que el modelo sigue bien la lente donde hubo esquinas. La cobertura de 50 % es el punto débil: el tablero casi no pasó por las orillas, y ahí el modelo extrapola (la estabilidad de la lente pasa de 0.4 px donde hubo esquinas a 2.2 px donde no). Para la medida del cordón basta con que el tablero cubra la zona de la imagen donde aparece el cordón; para usar toda la imagen, conviene grabar otro video llevando el tablero a las orillas y esquinas.

---

## 8. Pruebas

```powershell
py -3.12 -m pytest
```

Las 29 pruebas usan fotos sintéticas de una cámara parecida a la Hikvision (con píxeles no cuadrados, distorsión, ruido, la boquilla tapando parte del tablero y la imagen en espejo) y comprueban que: la proyección coincide con `cv2.fisheye.projectPoints`; la inversa vuelve al mismo píxel; la detección encuentra las esquinas, descarta las tapadas a medias y resuelve el espejo; la calibración recupera la cámara verdadera y rechaza una foto mala; la validación cruzada da un error del orden del ruido; la rectificación deja rectas las filas del tablero; y los scripts funcionan de punta a punta, incluida la medida de longitudes sobre un plano inclinado.

---

## 9. Referencias

* J. Kannala, S. S. Brandt. *A generic camera model and calibration method for conventional, wide-angle, and fish-eye lenses.* IEEE TPAMI 28(8), 2006. [doi:10.1109/TPAMI.2006.153](https://doi.org/10.1109/TPAMI.2006.153)
* Z. Zhang. *A flexible new technique for camera calibration.* IEEE TPAMI 22(11), 2000. [doi:10.1109/34.888718](https://doi.org/10.1109/34.888718)
* S. Garrido-Jurado, R. Muñoz-Salinas, F. J. Madrid-Cuevas, M. J. Marín-Jiménez. *Automatic generation and detection of highly reliable fiducial markers under occlusion.* Pattern Recognition 47(6), 2014. [doi:10.1016/j.patcog.2014.01.005](https://doi.org/10.1016/j.patcog.2014.01.005)
* OpenCV, módulo `cv2.fisheye` y detector ChArUco (`cv2.aruco.CharucoDetector`), versión 4.7 o posterior.

---

## 10. Versiones

* **2.1.0**: rectificación (`scripts/rectificar.py`) con prueba de rectitud.
* **2.0.0**: proyecto reorganizado con solo el modelo de ojo de pez y el tablero ChArUco, un script para cada paso y pruebas nuevas.
* La versión anterior, con el tablero de ajedrez, los modelos estándar, racional y (P1), y la comparación entre modelos, está completa en la rama [`respaldo-cuatro-modelos`](https://github.com/jcastanoch/CalibracionDeCamara/tree/respaldo-cuatro-modelos).
