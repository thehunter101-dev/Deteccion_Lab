#!/usr/bin/env python3
"""
yolov4_person_detection.py
Detección de personas en un vídeo con YOLOv4 + OpenCV DNN.
Correcciones aplicadas:
- confidence = objectness * class_score
- uso de cv2.dnn.NMSBoxes para NMS
- clamp de coordenadas antes de dibujar
- cap.release() y cv2.destroyAllWindows() fuera del bucle principal
- espera por frame calculada a partir del FPS del video
- opción para usar CUDA si OpenCV está compilado con soporte
"""

import os
import cv2
import imutils
import numpy as np

# Rutas (ajusta si es necesario)
WEIGHTS = "./yolov4.weights"
CFG = "./yolov4.cfg"
NAMES = "./coco.names"
VIDEO = "./video1.mp4"

# Parámetros
INPUT_WIDTH = 416
INPUT_HEIGHT = 416
MAX_DISPLAY_WIDTH = 800
SCORE_THRESHOLD = 0.5   # umbral mínimo para considerar detección
NMS_THRESHOLD = 0.5     # umbral IoU para supresión no máxima
USE_CUDA = False        # pon True si OpenCV fue compilado con CUDA

def clamp(val, low, high):
    return max(low, min(high, val))

def load_yolo(weights, cfg, use_cuda=False):
    if not os.path.exists(weights) or not os.path.exists(cfg):
        raise FileNotFoundError("No se encuentran los archivos de pesos o cfg.")
    net = cv2.dnn.readNetFromDarknet(cfg, weights)
    if use_cuda:
        # Sólo funciona si OpenCV fue compilado con CUDA
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
    return net

def get_output_layer_names(net):
    layer_names = net.getLayerNames()
    try:
        # net.getUnconnectedOutLayers() puede devolver array Nx1 o similar
        outs = net.getUnconnectedOutLayers()
        # Manejar diferentes formatos de retorno
        if hasattr(outs, "flatten"):
            indices = outs.flatten().tolist()
        else:
            indices = [int(i[0]) for i in outs]
        return [layer_names[i - 1] for i in indices]
    except Exception:
        # Fallback
        return [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten().tolist()]

def main():
    # Comprobar ficheros
    if not os.path.exists(NAMES):
        raise FileNotFoundError("No se encuentra el fichero coco.names")
    with open(NAMES, "r") as f:
        classes = [line.strip() for line in f.readlines()]

    net = load_yolo(WEIGHTS, CFG, use_cuda=USE_CUDA)
    output_layers = get_output_layer_names(net)

    # Abrir vídeo
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el vídeo: {VIDEO}")

    # Obtener FPS para sincronizar la reproducción
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = None
    delay_ms = max(1, int(100/ fps)) if fps else 1

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Redimensionar para velocidad y coherencia visual
            frame = imutils.resize(frame, width=min(MAX_DISPLAY_WIDTH, frame.shape[1]))
            height, width = frame.shape[:2]

            # Preprocesamiento para la red
            blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (INPUT_WIDTH, INPUT_HEIGHT), swapRB=True, crop=False)
            net.setInput(blob)
            layer_outputs = net.forward(output_layers)

            boxes = []         # en formato [x, y, w, h] para cv2.dnn.NMSBoxes
            confidences = []
            class_ids = []

            # Parsear salidas
            for output in layer_outputs:
                for detection in output:
                    scores = detection[5:]
                    class_id = int(np.argmax(scores))
                    class_score = float(scores[class_id])
                    objectness = float(detection[4])
                    confidence = objectness * class_score  # CORRECCIÓN: multiplicar objectness * class_score

                    # Filtrar por confianza y por clase 'person' (índice 0 en COCO)
                    if confidence > SCORE_THRESHOLD and class_id == 0:
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)

                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)

                        # Guardar en formato (x,y,w,h)
                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)

            # Aplicar NMS con OpenCV (maneja el caso de boxes vacías)
            indices = []
            if len(boxes) > 0:
                # cv2.dnn.NMSBoxes devuelve lista de índices o una matriz
                nms_result = cv2.dnn.NMSBoxes(boxes, confidences, SCORE_THRESHOLD, NMS_THRESHOLD)
                # Normalizar salida a lista de enteros
                if isinstance(nms_result, (list, tuple)) and len(nms_result) > 0 and isinstance(nms_result[0], (list, tuple, np.ndarray)):
                    indices = [i[0] for i in nms_result]
                elif isinstance(nms_result, np.ndarray):
                    try:
                        indices = nms_result.flatten().tolist()
                    except Exception:
                        indices = nms_result.tolist()
                else:
                    # caso: lista vacía o formato simple
                    try:
                        indices = [int(i) for i in nms_result]
                    except Exception:
                        indices = []

            # Dibujar resultados
            for i in indices:
                x, y, w, h = boxes[i]
                # Clampear coordenadas a los límites de la imagen
                x1 = clamp(x, 0, width - 1)
                y1 = clamp(y, 0, height - 1)
                x2 = clamp(x + w, 0, width - 1)
                y2 = clamp(y + h, 0, height - 1)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                label = f"{classes[class_ids[i]]}: {confidences[i]:.2f}"
                cv2.putText(frame, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            # Mostrar la imagen redimensionada (mantener anchura constante)
            output_width = MAX_DISPLAY_WIDTH
            output_height = int(frame.shape[0] * output_width / frame.shape[1])
            img_resized = cv2.resize(frame, (output_width, output_height))

            cv2.imshow("YOLOv4 - Person detection", img_resized)

            key = cv2.waitKey(delay_ms) & 0xFF
            if key == ord('q'):
                break

    except KeyboardInterrupt:
        print("Interrumpido por el usuario")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()