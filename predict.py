# predict.py  (drop-in)
import os, json, warnings, joblib
import numpy as np
import torch

try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except Exception:
    pass

def _resolve_inference_dir(inference_dir: str) -> str:
    """
    Return an absolute path to the model artifacts directory.
    Tries:
      1) absolute path as-is
      2) relative to CWD
      3) relative to this file's directory
      4) common sibling names: inference_models, models, weights, artifacts
    """
    if inference_dir and os.path.isabs(inference_dir) and os.path.isdir(inference_dir):
        return inference_dir

    # 2) CWD
    if inference_dir and os.path.isdir(inference_dir):
        return os.path.abspath(inference_dir)

    here = os.path.abspath(os.path.dirname(__file__))

    # 3) relative to this file
    if inference_dir:
        cand = os.path.join(here, inference_dir)
        if os.path.isdir(cand):
            return cand

    # 4) try common names under here and CWD
    names = [inference_dir] if inference_dir else []
    names += ["inference_models", "models", "weights", "artifacts"]
    for base in (here, os.getcwd()):
        for name in names:
            if not name:
                continue
            cand = os.path.join(base, name)
            if os.path.isdir(cand):
                return cand

    raise FileNotFoundError(f"Missing inference_dir: {inference_dir} (tried CWD and {here})")

def _list_files(dirpath: str) -> str:
    try:
        return ", ".join(sorted(os.listdir(dirpath))[:50])
    except Exception:
        return "<unreadable>"

def _pick_device_and_model(inf_dir: str, preferred: str = "auto"):
    """
    Choose device + model file with graceful fallbacks:
      Preferred files:
        model_traced_cuda.pt / model_traced_cpu.pt
      Fallbacks (device-agnostic):
        model_traced.pt, model_scripted.pt, model.pt
    """
    # primary candidates
    cuda_path = os.path.join(inf_dir, "model_traced_cuda.pt")
    cpu_path  = os.path.join(inf_dir, "model_traced_cpu.pt")

    # fallbacks
    generic = [
        os.path.join(inf_dir, "model_traced.pt"),
        os.path.join(inf_dir, "model_scripted.pt"),
        os.path.join(inf_dir, "model.pt"),
    ]

    has_cuda = torch.cuda.is_available()
    cuda_ok = has_cuda and os.path.exists(cuda_path)
    cpu_ok  = os.path.exists(cpu_path)

    def pick_generic():
        for g in generic:
            if os.path.exists(g):
                # Map to requested device; TorchScript can usually move
                dev = torch.device("cuda") if (preferred == "cuda" and has_cuda) else torch.device("cpu")
                return dev, g
        # none found -> helpful error
        raise FileNotFoundError(
            "No TorchScript model file found. Expected one of: "
            f"'model_traced_cuda.pt', 'model_traced_cpu.pt', 'model_traced.pt', "
            f"'model_scripted.pt', 'model.pt' in {inf_dir}. "
            f"Found: [{_list_files(inf_dir)}]"
        )

    if preferred == "cuda":
        if cuda_ok: return torch.device("cuda"), cuda_path
        if cpu_ok:  return torch.device("cpu"), cpu_path
        return pick_generic()

    if preferred == "cpu":
        if cpu_ok:  return torch.device("cpu"), cpu_path
        # allow generic on CPU
        return pick_generic()

    # auto
    if cuda_ok: return torch.device("cuda"), cuda_path
    if cpu_ok:  return torch.device("cpu"), cpu_path
    return pick_generic()

def _build_sensor_indices(cols, sensor_types):
    idx = {s: [] for s in sensor_types}
    for i, c in enumerate(cols):
        low = c.lower()
        for s in sensor_types:
            if s.lower() in low:
                idx[s].append(i)
                break
    return idx

def _scale_by_type(x_2d, scalers_by_type, indices_by_type):
    x2 = x_2d.copy()
    for stype, idxs in indices_by_type.items():
        if stype in scalers_by_type and idxs:
            x2[:, idxs] = scalers_by_type[stype].transform(x_2d[:, idxs])
    return x2

class _TargetMinMax:
    def __init__(self, y_min, y_max, invert=True):
        self.y_min = np.asarray(y_min, dtype=float)
        self.y_max = np.asarray(y_max, dtype=float)
        self.invert = bool(invert)
    def _rng(self):
        r = self.y_max - self.y_min
        r[r == 0.0] = 1.0
        return r
    def inverse(self, arr):
        out = arr * self._rng() + self.y_min
        return -out if self.invert else out

class GRFInferencer:
    def __init__(self, inference_dir: str, preferred_device: str = "auto"):
        if preferred_device not in ("auto", "cpu", "cuda"):
            raise ValueError("preferred_device must be 'auto', 'cpu', or 'cuda'.")

        inf_dir = _resolve_inference_dir(inference_dir)
        self.inference_dir = inf_dir

        # load scalers/meta
        sensor_scalers_path = os.path.join(inf_dir, "sensor_scalers.joblib")
        scaler_meta_path    = os.path.join(inf_dir, "scaler_meta.json")
        target_scaler_path  = os.path.join(inf_dir, "target_scaler.json")

        if not os.path.exists(sensor_scalers_path) or not os.path.exists(scaler_meta_path) or not os.path.exists(target_scaler_path):
            raise FileNotFoundError(
                "Missing required files in inference_dir.\n"
                f"Required: sensor_scalers.joblib, scaler_meta.json, target_scaler.json\n"
                f"in: {inf_dir}\nFound: [{_list_files(inf_dir)}]"
            )

        self.sensor_scalers = joblib.load(sensor_scalers_path)
        with open(scaler_meta_path, "r") as f:
            self.smeta = json.load(f)  # {"sensor_types":[...], "sensor_columns":[...]}
        with open(target_scaler_path, "r") as f:
            tmeta = json.load(f)
        self.y_scaler = _TargetMinMax(tmeta["y_min"], tmeta["y_max"], tmeta.get("invert", True))

        self.expected_cols = self.smeta["sensor_columns"]
        self.indices_by_type = _build_sensor_indices(self.expected_cols, self.smeta["sensor_types"])
        self.out_dim = int(np.asarray(tmeta["y_min"]).shape[0])

        # pick model & device
        self.device, model_path = _pick_device_and_model(inf_dir, preferred_device)
        self.model = torch.jit.load(model_path, map_location=self.device).eval()

    def predict(self, sequences, input_columns=None):
        seqs = []
        for s in sequences:
            arr = np.asarray(s, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError("Each stride must be 2D (T, D).")
            seqs.append(arr)

        if input_columns is not None:
            name_to_idx = {n: i for i, n in enumerate(input_columns)}
            missing = [n for n in self.expected_cols if n not in name_to_idx]
            if missing:
                raise KeyError(f"Your input_columns are missing required features: {missing}")
            take = [name_to_idx[n] for n in self.expected_cols]
            seqs = [s[:, take] for s in seqs]

        preds = []
        for x in seqs:
            x_scaled = _scale_by_type(x, self.sensor_scalers, self.indices_by_type)
            T = x_scaled.shape[0]
            xt = torch.tensor(x_scaled, dtype=torch.float32, device=self.device).unsqueeze(0)
            lengths = torch.tensor([T], dtype=torch.long, device=self.device)
            with torch.no_grad():
                yhat = self.model(xt, lengths)
                yhat = yhat[0, :T].detach().cpu().numpy()
            preds.append(self.y_scaler.inverse(yhat))
        return preds

def load_inferencer(inference_dir: str, preferred_device: str = "auto") -> GRFInferencer:
    return GRFInferencer(inference_dir, preferred_device)
