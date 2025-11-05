# GRFPredictor.py
import re
import numpy as np
import time
from collections import deque
from .const import (
    WAIT_PREDICTION, PREDICTION_DONE, MAX_BUFFER_LEN, DATA_MARGIN_AFTER_STEP,
    IMU_LIST, IMU_FIELDS, R_FOOT
)
from .predict import load_inferencer  # TorchScript API


class GRFPredictor:
    """
    Online GRF predictor (6 channels).
    Model output order (from training): [Lx, Rx, Ly, Ry, Lz, Rz]
    Buffer/storage order (canonical):   [Lx, Ly, Lz, Rx, Ry, Rz]
    """
    def __init__(self, weight: float,
                 inference_dir: str = "models",
                 preferred_device: str = "auto",
                 multiply_by_weight: bool = True):
        self.weight = float(weight)
        self.multiply_by_weight = bool(multiply_by_weight)

        # Each record: [packet, Lx, Ly, Lz, Rx, Ry, Rz, stance_flag, max_dict]
        self.data_buffer = deque(maxlen=MAX_BUFFER_LEN)
        self.data_margin_after_step = DATA_MARGIN_AFTER_STEP
        self.last_infer_ms = 0.0

        self.infer = load_inferencer(inference_dir, preferred_device=preferred_device)
        self._row_plan = self._compile_row_plan(self.infer.expected_cols)

    def update_stream(self, data, gait_phase):
        # Append one frame; predictions will overwrite later.
        self.data_buffer.append([data, 0., 0., 0., 0., 0., 0., 0, None])

        package = data[R_FOOT]['Package']

        if gait_phase.current_phase == WAIT_PREDICTION:
            if package - gait_phase.second_strike_package >= self.data_margin_after_step - 1:
                step_len = int(
                    gait_phase.second_strike_package
                    - gait_phase.first_strike_package
                    + self.data_margin_after_step
                )
                if step_len <= len(self.data_buffer):
                    # Build (T, D) in expected feature order (no padding needed).
                    seq = self._buffer_to_sequence(step_len)

                    # Predict -> (T, 6) in TRAINING ORDER: [Lx, Rx, Ly, Ry, Lz, Rz]
                    start_t = time.perf_counter()
                    yhat = self.infer.predict([seq])[0]
                    if self.multiply_by_weight:
                        yhat = yhat * self.weight
                    infer_ms = (time.perf_counter() - start_t) * 1000.0
                    self.last_infer_ms = infer_ms
                    print(f"[GRFPredictor] Inference time: {infer_ms:.3f} ms")

                    # Trim length
                    T = min(step_len, yhat.shape[0])

                    # Re-map to canonical order: [Lx, Ly, Lz, Rx, Ry, Rz]
                    # training order indices:
                    # 0=Lx, 1=Rx, 2=Ly, 3=Ry, 4=Lz, 5=Rz
                    Lx = yhat[:T, 0]
                    Rx = yhat[:T, 1]
                    Ly = yhat[:T, 2]
                    Ry = yhat[:T, 3]
                    Lz = yhat[:T, 4]
                    Rz = yhat[:T, 5]

                    # stance flags within stride except trailing margin
                    stance_upto = max(0, step_len - self.data_margin_after_step)
                    for i in range(stance_upto):
                        self.data_buffer[-step_len + i][7] = 1  # stance_flag at index 7

                    # write 6 channels back per sample (pad beyond T with zeros)
                    for i in range(step_len):
                        rec = self.data_buffer[-step_len + i]
                        if i < T:
                            rec[1] = float(Lx[i])  # Lx
                            rec[2] = float(Ly[i])  # Ly
                            rec[3] = float(Lz[i])  # Lz
                            rec[4] = float(Rx[i])  # Rx
                            rec[5] = float(Ry[i])  # Ry
                            rec[6] = float(Rz[i])  # Rz
                        else:
                            rec[1] = rec[2] = rec[3] = rec[4] = rec[5] = rec[6] = 0.0

                    # peak stats for optional feedback
                    pred_max = {
                        "LGRF_x": float(np.max(Lx)) if T else 0.0,
                        "LGRF_y": float(np.max(Ly)) if T else 0.0,
                        "LGRF_z": float(np.max(Lz)) if T else 0.0,
                        "RGRF_x": float(np.max(Rx)) if T else 0.0,
                        "RGRF_y": float(np.max(Ry)) if T else 0.0,
                        "RGRF_z": float(np.max(Rz)) if T else 0.0,
                    }
                    pred_max["infer_ms"] = float(infer_ms)
                    self.data_buffer[-step_len][8] = pred_max  # attach to first row of stride

                gait_phase.current_phase = PREDICTION_DONE

        if len(self.data_buffer) == MAX_BUFFER_LEN:
            return [self.data_buffer.popleft()]
        return []

    # ---- helpers ----
    def _buffer_to_sequence(self, step_length: int) -> np.ndarray:
        tail = list(self.data_buffer)[-step_length:]
        T = len(tail)
        D = len(self._row_plan)
        out = np.zeros((T, D), dtype=np.float32)
        for t, rec in enumerate(tail):
            pkt = rec[0]
            for j, (sensor_idx, field_key) in enumerate(self._row_plan):
                out[t, j] = float(pkt[sensor_idx][field_key])
        return out

    def _compile_row_plan(self, expected_cols):
        plan = []
        for col in expected_cols:
            sensor_name = self._extract_segment(col)
            field_key   = self._extract_field_key(col)
            try:
                sensor_idx = IMU_LIST.index(sensor_name)
            except ValueError as e:
                raise ValueError(
                    f"Model feature '{col}' refers to '{sensor_name}', "
                    f"which isn't in IMU_LIST={IMU_LIST}."
                ) from e
            if field_key not in IMU_FIELDS:
                raise ValueError(
                    f"Parsed field '{field_key}' from '{col}', not in IMU_FIELDS={IMU_FIELDS}."
                )
            plan.append((sensor_idx, field_key))
        return plan

    @staticmethod
    def _extract_segment(col_name: str) -> str:
        for seg in IMU_LIST:
            if seg in col_name:
                return seg
        raise ValueError(f"Couldn’t find any known segment from {IMU_LIST} in '{col_name}'")

    @staticmethod
    def _extract_field_key(col_name: str) -> str:
        m = re.search(r'(Accel|Gyro)\s*([XYZ])', col_name, re.IGNORECASE)
        if m:
            return f"{m.group(1).capitalize()}{m.group(2).upper()}"
        m2 = re.search(r'(Accel|Gyro)[^A-Za-z]?[_-]([XYZ])\b', col_name, re.IGNORECASE)
        if m2:
            return f"{m2.group(1).capitalize()}{m2.group(2).upper()}"
        for k in IMU_FIELDS:
            if k in col_name:
                return k
        raise ValueError(f"Couldn’t parse field/axis from feature name '{col_name}'")
