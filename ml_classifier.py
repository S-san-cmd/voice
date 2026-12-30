import os
import numpy as np

try:
    import joblib
except ImportError:
    joblib = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
PORTABLE_MODEL_PATH = os.path.join(BASE_DIR, "model_portable.npz")

_LAST_LOAD_ERROR = None


class PortableRandomForest:
    """scikit-learn / pickle のバージョンに依存せず推論できる RandomForestClassifier ラッパー"""

    def __init__(self, classes, tree_offsets, children_left, children_right,
                 feature, threshold, value, missing_go_to_left=None):
        self.classes_ = np.asarray(classes)
        self.tree_offsets = np.asarray(tree_offsets, dtype=np.int32)
        self.children_left = np.asarray(children_left, dtype=np.int32)
        self.children_right = np.asarray(children_right, dtype=np.int32)
        self.feature = np.asarray(feature, dtype=np.int32)
        self.threshold = np.asarray(threshold, dtype=np.float64)
        self.value = np.asarray(value, dtype=np.float64)
        self.missing_go_to_left = (
            np.asarray(missing_go_to_left, dtype=np.uint8)
            if missing_go_to_left is not None
            else None
        )
        self.n_estimators = len(self.tree_offsets) - 1
        self.n_classes = len(self.classes_)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        n_samples = X.shape[0]
        probs = np.zeros((n_samples, self.n_classes), dtype=np.float64)

        for s in range(n_samples):
            row = X[s]
            acc = np.zeros(self.n_classes, dtype=np.float64)
            for t in range(self.n_estimators):
                offset = int(self.tree_offsets[t])
                node = 0
                while True:
                    idx = offset + node
                    left = int(self.children_left[idx])
                    if left == -1:
                        leaf_val = self.value[idx]
                        total = float(leaf_val.sum())
                        if total > 0.0:
                            acc += leaf_val / total
                        break
                    feat_idx = int(self.feature[idx])
                    x_val = float(row[feat_idx])
                    if np.isnan(x_val):
                        go_left = (
                            bool(self.missing_go_to_left[idx])
                            if self.missing_go_to_left is not None
                            else True
                        )
                        node = left if go_left else int(self.children_right[idx])
                    elif x_val <= float(self.threshold[idx]):
                        node = left
                    else:
                        node = int(self.children_right[idx])
            probs[s] = acc / self.n_estimators

        return probs

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def export_portable_model(model, output_path=PORTABLE_MODEL_PATH):
    """学習済み RandomForestClassifier をバージョン非依存の .npz 形式で保存する"""
    tree_offsets = [0]
    children_left_list = []
    children_right_list = []
    feature_list = []
    threshold_list = []
    value_list = []
    missing_list = []

    for est in model.estimators_:
        t = est.tree_
        children_left_list.append(t.children_left.astype(np.int32))
        children_right_list.append(t.children_right.astype(np.int32))
        feature_list.append(t.feature.astype(np.int32))
        threshold_list.append(t.threshold.astype(np.float64))
        # shape: (n_nodes, 1, n_classes) -> (n_nodes, n_classes)
        value_list.append(t.value[:, 0, :].astype(np.float64))
        state = t.__getstate__()
        nodes = state.get("nodes")
        if nodes is not None and "missing_go_to_left" in nodes.dtype.names:
            missing_list.append(nodes["missing_go_to_left"].astype(np.uint8))
        else:
            missing_list.append(np.ones(t.node_count, dtype=np.uint8))
        tree_offsets.append(tree_offsets[-1] + t.node_count)

    np.savez_compressed(
        output_path,
        classes=np.asarray(model.classes_, dtype=str),
        tree_offsets=np.asarray(tree_offsets, dtype=np.int32),
        children_left=np.concatenate(children_left_list),
        children_right=np.concatenate(children_right_list),
        feature=np.concatenate(feature_list),
        threshold=np.concatenate(threshold_list),
        value=np.concatenate(value_list, axis=0),
        missing_go_to_left=np.concatenate(missing_list),
    )
    return output_path


def get_last_load_error():
    return _LAST_LOAD_ERROR


def load_model():
    global _LAST_LOAD_ERROR
    _LAST_LOAD_ERROR = None
    errors = []

    if os.path.exists(PORTABLE_MODEL_PATH):
        try:
            with np.load(PORTABLE_MODEL_PATH, allow_pickle=False) as data:
                return PortableRandomForest(
                    classes=data["classes"],
                    tree_offsets=data["tree_offsets"],
                    children_left=data["children_left"],
                    children_right=data["children_right"],
                    feature=data["feature"],
                    threshold=data["threshold"],
                    value=data["value"],
                    missing_go_to_left=data["missing_go_to_left"]
                    if "missing_go_to_left" in data.files
                    else None,
                )
        except Exception as e:
            errors.append(f"model_portable.npz の読み込みに失敗: {type(e).__name__}: {e}")

    if joblib is not None and os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            errors.append(f"model.pkl の読み込みに失敗: {type(e).__name__}: {e}")

    if errors:
        _LAST_LOAD_ERROR = " / ".join(errors)
    return None

def predict_voice(features, model):
    from rule_classifier import estimate_vtl
    vtl = estimate_vtl(features.get('f1_median', 0), 
                       features.get('f2_median', 0), 
                       features.get('f3_median', 0), 
                       features.get('f4_median', 0))
                       
    row = [
        features.get('f0_median', 0),
        features.get('f1_median', 0),
        features.get('f2_median', 0),
        features.get('f3_median', 0),
        features.get('f4_median', 0),
        features.get('f0_std', 0),
        features.get('f1_std', 0),
        features.get('f2_std', 0),
        features.get('f3_std', 0),
        features.get('f4_std', 0),
        vtl,
        features.get('hnr_median', 0),
        features.get('jitter', 0),
        features.get('shimmer', 0),
        features.get('h1_db', 0.0),
        features.get('a1_db', 0.0),
        features.get('a2_db', 0.0),
        features.get('a3_db', 0.0),
        features.get('h1_a1', 0.0),
        features.get('h1_a3', 0.0)
    ]
    
    mfcc = features.get('mfcc_mean', [])
    if len(mfcc) < 20:
        mfcc = mfcc + [0]*(20-len(mfcc))
    row.extend(mfcc)

    mfcc_s = features.get('mfcc_std', [])
    if len(mfcc_s) < 20:
        mfcc_s = mfcc_s + [0]*(20-len(mfcc_s))
    row.extend(mfcc_s)
    
    X = np.array([row])
    
    pred_class = model.predict(X)[0]
    
    try:
        probs = model.predict_proba(X)[0]
        classes = model.classes_
        prob_dict = {classes[i]: float(probs[i]) for i in range(len(classes))}
        prob_dict = dict(sorted(prob_dict.items(), key=lambda item: item[1], reverse=True))
    except:
        prob_dict = {}
        
    return pred_class, prob_dict
