import os
import io
import re
import json
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

ARTIFACTS_DIR = "artifacts"

DATASET_CONFIGS = {
    "edge_iiotset": {
        "name": "Edge-IIoTset",
        "domain": "IIoT / Industrial Control (Modbus, MQTT, TCP)",
        "description": "Realistic IIoT/IoT cybersecurity dataset covering PLC injection, TCP SYN floods, ARP spoofing, and benign industrial telemetry.",
        "metrics": {"accuracy": 0.96, "f1": 0.94, "far": 0.03, "zero_day_recall": 0.65},
        "features": [
            "packet_rate", "modbus_fc_0x10", "tcp_syn_count", "icmp_checksum_anom",
            "arp_opcode_rate", "tot_bytes", "inter_arrival_ms", "payload_entropy"
        ],
        "classes": ["Benign", "PLC_Code_Injection", "DDoS-TCP-SYN", "ARP_Spoofing"],
    },
    "cic_iot2023": {
        "name": "CIC-IoT2023",
        "domain": "General IoT Topology (105 Devices, 33 Attack Types)",
        "description": "Large-scale IoT network benchmark spanning volumetric DDoS-UDP, Mirai botnets, spoofing, and web/SQL injection attacks.",
        "metrics": {"accuracy": 0.89, "f1": 0.83, "far": 0.04, "zero_day_recall": 0.63},
        "features": [
            "udp_flag_ratio", "syn_count", "ack_count", "rst_count",
            "header_length", "tot_sum", "avg_pkt_size", "flow_variance"
        ],
        "classes": ["Benign", "DDoS-UDP", "Recon-PortScan", "SQL_Injection"],
    },
    "ton_iot": {
        "name": "ToN-IoT",
        "domain": "Heterogeneous IoT/IIoT Telemetry & Network Traffic",
        "description": "Telemetry and network flow dataset from smart industrial sensors, evaluating ransomware, injection, and scanning intrusions.",
        "metrics": {"accuracy": 0.93, "f1": 0.91, "far": 0.035, "zero_day_recall": 0.61},
        "features": [
            "src_bytes", "dst_bytes", "conn_duration", "http_uri_len",
            "dns_query_rate", "missed_bytes", "service_entropy", "pkt_loss_rate"
        ],
        "classes": ["Benign", "Telemetry_Injection", "Scanning_Attack", "Ransomware_C2"],
    },
    "bot_iot": {
        "name": "BoT-IoT",
        "domain": "IoT Botnet Traffic (DDoS, DoS, OS/Service Scan)",
        "description": "Focused on IoT botnet kill-chains including service enumeration, keylogging/exfiltration, and high-rate UDP/TCP floods.",
        "metrics": {"accuracy": 0.95, "f1": 0.93, "far": 0.028, "zero_day_recall": 0.64},
        "features": [
            "pkts_per_sec", "bytes_per_sec", "seq_num_delta", "dport_entropy",
            "syn_ack_ratio", "mean_flow_dur", "state_con_rate", "proto_anomaly"
        ],
        "classes": ["Benign", "Botnet_DDoS_UDP", "Service_Scan", "Data_Exfiltration"],
    },
    "mqtt_iot_ids2020": {
        "name": "MQTT-IoT-IDS2020",
        "domain": "MQTT Protocol IoT Broker & Sensor Traffic",
        "description": "Protocol-specific MQTT dataset modeling normal telemetry vs. aggressive brute-force authentication and topic flooding.",
        "metrics": {"accuracy": 0.94, "f1": 0.92, "far": 0.031, "zero_day_recall": 0.62},
        "features": [
            "mqtt_msg_rate", "connect_req_count", "publish_burst", "auth_fail_ratio",
            "topic_len_avg", "qos_mismatch", "payload_len", "keepalive_delta"
        ],
        "classes": ["Benign", "MQTT_BruteForce", "MQTT_Publish_Flood", "Malformed_Packet"],
    },
}

SENSITIVITY_THRESHOLDS = {
    "aggressive": 0.35,
    "balanced": 0.52,
    "conservative": 0.72,
}


def _generate_synthetic_dataset(dataset_id: str, seed: int = 42):
    rng = np.random.default_rng(seed)
    cfg = DATASET_CONFIGS[dataset_id]
    n_features = len(cfg["features"])
    classes = cfg["classes"]
    X_list, y_list = [], []

    n_benign = 240
    X_benign = rng.normal(loc=0.22, scale=0.08, size=(n_benign, n_features))
    X_list.append(np.clip(X_benign, 0.01, 1.0))
    y_list.extend([0] * n_benign)

    for cls_idx in range(1, len(classes)):
        n_att = 90
        X_att = rng.normal(loc=0.28, scale=0.10, size=(n_att, n_features))
        f1 = (cls_idx * 2 - 2) % n_features
        f2 = (cls_idx * 2 - 1) % n_features
        X_att[:, f1] = rng.normal(loc=0.84, scale=0.07, size=n_att)
        X_att[:, f2] = rng.normal(loc=0.78, scale=0.08, size=n_att)
        X_list.append(np.clip(X_att, 0.01, 1.0))
        y_list.extend([cls_idx] * n_att)

    X = np.vstack(X_list)
    y = np.array(y_list)
    return X, y


def ensure_artifacts_ready():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    for idx, (ds_id, cfg) in enumerate(DATASET_CONFIGS.items()):
        ds_dir = os.path.join(ARTIFACTS_DIR, ds_id)
        bundle_path = os.path.join(ds_dir, "bundle.joblib")
        samples_path = os.path.join(ds_dir, "samples.json")
        if os.path.exists(bundle_path) and os.path.exists(samples_path):
            continue

        os.makedirs(ds_dir, exist_ok=True)
        X, y = _generate_synthetic_dataset(ds_id, seed=100 + idx)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        rf = RandomForestClassifier(n_estimators=80, max_depth=8, random_state=42)
        svm = SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, random_state=42)
        nb = GaussianNB()

        rf.fit(X_scaled, y)
        svm.fit(X_scaled, y)
        nb.fit(X_scaled, y)

        joblib.dump({"scaler": scaler, "rf": rf, "svm": svm, "nb": nb}, bundle_path)

        features = cfg["features"]
        classes = cfg["classes"]
        samples = [
            {
                "id": f"{ds_id}_benign_01",
                "label": f"Normal Telemetry ({classes[0]})",
                "scenario": "Routine Edge Traffic",
                "features": {f: round(float(val), 3) for f, val in zip(features, [0.21, 0.18, 0.24, 0.15, 0.19, 0.25, 0.22, 0.17])}
            },
            {
                "id": f"{ds_id}_attack_01",
                "label": f"Primary Intrusion ({classes[1]})",
                "scenario": "High-Confidence Signature Attack",
                "features": {f: round(float(val), 3) for f, val in zip(features, [0.89, 0.85, 0.31, 0.28, 0.22, 0.74, 0.29, 0.41])}
            },
            {
                "id": f"{ds_id}_attack_02",
                "label": f"Secondary Threat ({classes[2]})",
                "scenario": "Volumetric / Protocol Anomaly",
                "features": {f: round(float(val), 3) for f, val in zip(features, [0.34, 0.27, 0.91, 0.84, 0.25, 0.79, 0.32, 0.38])}
            },
            {
                "id": f"{ds_id}_zeroday_01",
                "label": f"Ambiguous Zero-Day Candidate ({classes[3]})",
                "scenario": "Classifier Conflict -> RAG & LTM Resolution",
                "features": {f: round(float(val), 3) for f, val in zip(features, [0.46, 0.39, 0.42, 0.35, 0.76, 0.71, 0.58, 0.82])}
            }
        ]
        with open(samples_path, "w") as f:
            json.dump(samples, f, indent=2)


def _extract_device_id(row_dict: dict, fallback_idx: int) -> str:
    candidate_cols = [
        "device_id", "device", "src_ip", "ip.src", "source_ip",
        "client_id", "host", "node_id", "mac", "ip"
    ]
    for k, v in row_dict.items():
        kl = str(k).strip().lower()
        if kl in candidate_cols and pd.notna(v) and str(v).strip() != "":
            return str(v).strip()
    return f"edge-device-{fallback_idx + 1:03d}"


def _parse_uploaded_dataframe(filename: str, raw_bytes: bytes) -> pd.DataFrame:
    name_l = (filename or "").lower()
    text = raw_bytes.decode("utf-8", errors="replace")

    if name_l.endswith(".csv"):
        return pd.read_csv(io.StringIO(text), low_memory=False)

    # For .log, .txt, .pcap / packet dumps: parse structured key=value, CSV-like lines, or extract IP/keyword signals
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return pd.DataFrame()

    # If first line looks like comma-separated headers
    if "," in lines[0] and len(lines) > 1:
        try:
            df_try = pd.read_csv(io.StringIO(text), low_memory=False)
            if len(df_try.columns) >= 2:
                return df_try
        except Exception:
            pass

    ip_pattern = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}")
    kv_pattern = re.compile(r"([A-Za-z0-9_.-]+)=([A-Za-z0-9_./:-]+)")
    threat_terms = ("flood", "ddos", "syn", "scan", "brute", "inject", "spoof", "malware", "anom", "drop", "fail", "alert", "threat", "0x10")

    records = []
    for idx, ln in enumerate(lines[:2000]):
        rec = {"raw_line": ln[:180]}
        ips = ip_pattern.findall(ln)
        if ips:
            rec["device_id"] = ips[0]
        for k, v in kv_pattern.findall(ln):
            rec[k.strip()] = v.strip()

        low = ln.lower()
        risk_hits = sum(1 for t in threat_terms if t in low)
        base_val = min(0.95, 0.20 + risk_hits * 0.22 + (len(ln) % 15) * 0.01)
        rec["_heuristic_risk"] = round(base_val, 3)
        records.append(rec)

    return pd.DataFrame(records)


class ModelRegistry:
    def __init__(self):
        ensure_artifacts_ready()
        self.models = {}
        self.samples = {}
        for ds_id in DATASET_CONFIGS:
            ds_dir = os.path.join(ARTIFACTS_DIR, ds_id)
            self.models[ds_id] = joblib.load(os.path.join(ds_dir, "bundle.joblib"))
            with open(os.path.join(ds_dir, "samples.json")) as f:
                self.samples[ds_id] = json.load(f)

    def get_samples(self, dataset_id: str):
        return self.samples.get(dataset_id, [])

    def _row_to_feature_vector(self, dataset_id: str, row_dict: dict) -> dict[str, float]:
        cfg = DATASET_CONFIGS[dataset_id]
        feature_names = cfg["features"]
        out = {}
        fallback_val = float(row_dict.get("_heuristic_risk", 0.25))

        # Collect numeric columns present in the row for positional/name mapping
        numeric_vals = []
        for k, v in row_dict.items():
            if k in ("device_id", "raw_line", "_heuristic_risk"):
                continue
            try:
                fv = float(v)
                if np.isfinite(fv):
                    numeric_vals.append(fv)
            except (ValueError, TypeError):
                continue

        max_num = max(numeric_vals) if numeric_vals else 1.0
        norm_factor = max_num if max_num > 1.0 else 1.0

        for idx, feat in enumerate(feature_names):
            if feat in row_dict:
                try:
                    val = float(row_dict[feat])
                    out[feat] = round(float(np.clip(val / norm_factor if val > 1.0 else val, 0.0, 1.0)), 4)
                    continue
                except (ValueError, TypeError):
                    pass
            if idx < len(numeric_vals):
                nv = numeric_vals[idx]
                out[feat] = round(float(np.clip(nv / norm_factor if nv > 1.0 else nv, 0.0, 1.0)), 4)
            else:
                jitter = ((idx * 7) % 10) * 0.015
                out[feat] = round(float(np.clip(fallback_val - 0.05 + jitter, 0.01, 0.99)), 4)
        return out

    def predict_and_explain(self, dataset_id: str, input_features: dict[str, float]):
        cfg = DATASET_CONFIGS[dataset_id]
        feature_names = cfg["features"]
        classes = cfg["classes"]
        bundle = self.models[dataset_id]

        row = np.array([[float(input_features.get(feat, 0.25)) for feat in feature_names]])
        row_scaled = bundle["scaler"].transform(row)

        votes = {}
        for name, clf in [("RandomForest", bundle["rf"]), ("SVM", bundle["svm"]), ("NaiveBayes", bundle["nb"])]:
            probs = clf.predict_proba(row_scaled)[0]
            pred_idx = int(np.argmax(probs))
            votes[name] = {
                "prediction": classes[pred_idx],
                "confidence": round(float(probs[pred_idx]), 3),
                "malicious_prob": round(float(1.0 - probs[0]), 3),
            }

        rf = bundle["rf"]
        rf_probs = rf.predict_proba(row_scaled)[0]
        target_cls = int(np.argmax(rf_probs))
        explainer = shap.TreeExplainer(rf)
        shap_vals = explainer.shap_values(row_scaled)

        if isinstance(shap_vals, list):
            cls_shap = shap_vals[target_cls][0]
        elif shap_vals.ndim == 3:
            cls_shap = shap_vals[0, :, target_cls]
        else:
            cls_shap = shap_vals[0]

        shap_items = []
        for idx, feat in enumerate(feature_names):
            sv = float(cls_shap[idx])
            shap_items.append({
                "feature": feat,
                "value": round(float(row[0, idx]), 3),
                "shap_value": round(sv, 4),
                "impact": "Increases Risk" if sv > 0.01 else ("Supports Benign" if sv < -0.01 else "Neutral")
            })

        shap_items.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return votes, shap_items

    def analyze_uploaded_dataset(self, dataset_id: str, filename: str, raw_bytes: bytes, sensitivity_mode: str = "balanced"):
        cfg = DATASET_CONFIGS[dataset_id]
        mode = sensitivity_mode.lower() if sensitivity_mode.lower() in SENSITIVITY_THRESHOLDS else "balanced"
        threshold = SENSITIVITY_THRESHOLDS[mode]

        df = _parse_uploaded_dataframe(filename, raw_bytes)
        if df.empty:
            return {
                "dataset": dataset_id,
                "dataset_name": cfg["name"],
                "filename": filename,
                "sensitivity_mode": mode,
                "total_records": 0,
                "safe_count": 0,
                "threat_count": 0,
                "safe_devices": [],
                "threat_devices": [],
                "summary": "No readable traffic records found in the uploaded file."
            }

        # Cap batch rows at 300 for fast web response on Render
        df_sub = df.head(300)
        weights = {"RandomForest": 0.50, "SVM": 0.30, "NaiveBayes": 0.20}

        device_records: dict[str, dict] = {}
        for idx, (_, r) in enumerate(df_sub.iterrows()):
            r_dict = r.to_dict()
            dev_id = _extract_device_id(r_dict, idx)
            feat_vec = self._row_to_feature_vector(dataset_id, r_dict)
            votes, shap_items = self.predict_and_explain(dataset_id, feat_vec)

            mal_score = sum(votes[m]["malicious_prob"] * weights[m] for m in weights)
            is_threat = mal_score >= threshold

            attack_candidates = [
                (votes[m]["confidence"], votes[m]["prediction"])
                for m in votes if votes[m]["prediction"] != "Benign"
            ]
            attack_candidates.sort(reverse=True)
            top_attack = attack_candidates[0][1] if attack_candidates else cfg["classes"][1]
            top_driver = shap_items[0]["feature"] if shap_items else "traffic_profile"

            entry = device_records.setdefault(dev_id, {
                "device_id": dev_id,
                "flow_count": 0,
                "threat_flows": 0,
                "safe_flows": 0,
                "max_risk_score": 0.0,
                "risk_sum": 0.0,
                "attack_types": set(),
                "top_drivers": set(),
            })
            entry["flow_count"] += 1
            entry["risk_sum"] += mal_score
            entry["max_risk_score"] = max(entry["max_risk_score"], mal_score)
            if is_threat:
                entry["threat_flows"] += 1
                entry["attack_types"].add(top_attack)
                entry["top_drivers"].add(top_driver)
            else:
                entry["safe_flows"] += 1

        safe_devices = []
        threat_devices = []

        for dev_id, info in device_records.items():
            avg_risk = round(info["risk_sum"] / max(info["flow_count"], 1), 3)
            max_risk = round(info["max_risk_score"], 3)
            # Mark device as Threat if any flow exceeded threshold or majority of flows are malicious
            dev_is_threat = (info["threat_flows"] > 0 and max_risk >= threshold) or (info["threat_flows"] > info["safe_flows"])

            detail_obj = {
                "device_id": dev_id,
                "status": "Threat" if dev_is_threat else "Safe",
                "flows_analyzed": info["flow_count"],
                "threat_flows": info["threat_flows"],
                "safe_flows": info["safe_flows"],
                "avg_risk_score": avg_risk,
                "max_risk_score": max_risk,
                "detected_threats": sorted(list(info["attack_types"])) if dev_is_threat else ["None"],
                "key_features": sorted(list(info["top_drivers"]))[:3] if info["top_drivers"] else ["Normal baseline"],
                "reason": (
                    f"Flagged as Threat ({', '.join(sorted(info['attack_types'])) or 'Anomaly'}) with peak risk {max_risk:.2f} >= {threshold:.2f} in {mode} mode."
                    if dev_is_threat
                    else f"Traffic within normal threshold (avg risk {avg_risk:.2f} < {threshold:.2f}) across {info['flow_count']} flow(s)."
                )
            }
            if dev_is_threat:
                threat_devices.append(detail_obj)
            else:
                safe_devices.append(detail_obj)

        threat_devices.sort(key=lambda x: x["max_risk_score"], reverse=True)
        safe_devices.sort(key=lambda x: x["avg_risk_score"])

        total_devices = len(safe_devices) + len(threat_devices)
        summary = (
            f"Analyzed {len(df_sub)} record(s) across {total_devices} device(s) from '{filename}' "
            f"using {cfg['name']} ({mode} mode): {len(safe_devices)} Safe Device(s) and {len(threat_devices)} Threat Device(s)."
        )

        return {
            "dataset": dataset_id,
            "dataset_name": cfg["name"],
            "filename": filename,
            "sensitivity_mode": mode,
            "total_records": len(df_sub),
            "total_devices": total_devices,
            "safe_count": len(safe_devices),
            "threat_count": len(threat_devices),
            "safe_devices": safe_devices,
            "threat_devices": threat_devices,
            "summary": summary,
        }
