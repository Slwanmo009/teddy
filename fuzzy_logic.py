import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple

def trimf(x: float, a: float, b: float, c: float) -> float:
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return (x - a) / (b - a) if b != a else 1.0
    return (c - x) / (c - b) if c != b else 1.0

def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b != a else 1.0
    return (d - x) / (d - c) if d != c else 1.0

def probabilistic_or(alpha1: float, alpha2: float) -> float:
    return alpha1 + alpha2 - (alpha1 * alpha2)

DEFAULT_CENTROID_FALLBACK = 3.0

RISK_TERMS = {
    "minimal":  ("trapmf", 0,  0,  12, 20),
    "low":      ("trimf",  12, 25, 40),
    "moderate": ("trimf",  32, 48, 65),
    "high":     ("trimf",  58, 72, 85),
    "critical": ("trapmf", 78, 88, 100, 100),
}

RULE_CATEGORIES: Dict[str, List[str]] = {
    "cardiovascular": [
        "Cross_Decompensated_Cardiogenic_Hypoperfusion",
        "Cross_Cardiopulmonary_Hypoxic_Compensation",
        "Base_HR_Severe_Tachy",
        "Base_HR_Severe_Brady",
        "Base_BP_Crisis",
        "Base_BP_Stage2",
        "Base_BP_Hypotension",
    ],
    "respiratory": [
        "Cross_Decompensated_Respiratory_Failure",
        "Base_SpO2_Critical",
        "Base_SpO2_Low",
        "Cross_Hypoxic_Hypoperfusion_State",
        "Cross_Acute_Cerebrovascular_Risk",
    ],
    "metabolic": [
        "Cross_Encephalopathy_Metabolic_Derangement",
        "Base_BG_Severe_Hypoglycemia",
        "Cross_Neuroglycopenic_Cardiovascular_Depression",
        "Base_BG_Severe_Hyperglycemia",
        "Cross_Uncontrolled_Cardiometabolic_Syndrome",
        "Cross_Autonomic_Adrenergic_Activation",
        "Cross_Hypoglycemic_Neurogenic_Shock",
        "Cross_Microvascular_Ischemic_Hypoxia",
    ],
    "thermal": [
        "Base_Temp_Hyperpyrexia",
        "Base_Temp_Hypothermic",
        "Cross_Core_Hypothermia_Peripheral_Collapse",
        "Cross_Hyperpyrexic_Hemodynamic_Stress",
        "Cross_Febrile_Sympathetic_Hyperactivity",
        "Cross_Systemic_Inflammation_Index",
    ],
}

CONCERN_DESCRIPTIONS: Dict[str, str] = {
    "critical_hypoxia":          "critically low oxygen levels",
    "hypertensive_crisis":       "dangerously high blood pressure",
    "hyperpyrexia":              "extremely high body temperature",
    "severe_hypoglycemia":       "critically low blood sugar",
    "severe_bradycardia":        "dangerously slow heart rate",
    "severe_tachycardia":        "dangerously fast heart rate",
    "severe_hypotension":        "critically low blood pressure",
    "severe_hyperglycemia":      "critically high blood sugar",
    "hypoxic_cardiovascular":    "low oxygen combined with heart stress",
    "cardiometabolic_crisis":    "combined heart and metabolic emergency",
    "within_normal_limits":      "all vitals within acceptable range",
}

RECOMMENDATION_TEXT: Dict[str, str] = {
    "MONITOR_AT_HOME": "You can monitor your condition at home, but contact a doctor if symptoms worsen.",
    "SEE_DOCTOR":      "Please schedule a doctor's appointment soon.",
    "VISIT_HOSPITAL":  "Please visit a hospital as soon as possible.",
    "EMERGENCY_NOW":   "This is a medical emergency. Call emergency services immediately.",
}

class VitalSignsValidator:
    @staticmethod
    def validate(vitals: 'VitalSigns') -> Tuple[bool, List[str]]:
        errors = []
        bounds = {
            "hr":   (20.0,  250.0, "Heart Rate"),
            "spo2": (0.0,   100.0, "SpO2"),
            "temp": (25.0,  47.0,  "Temperature"),
            "sbp":  (40.0,  280.0, "Systolic BP"),
            "dbp":  (30.0,  180.0, "Diastolic BP"),
            "bg":   (10.0,  800.0, "Blood Glucose"),
        }
        for attr, (lo, hi, name) in bounds.items():
            val = getattr(vitals, attr)
            if val is not None and not (lo <= val <= hi):
                errors.append(
                    f"Physiological Artifact: {name} ({val}) outside plausible limits [{lo}-{hi}]."
                )
        if vitals.sbp is not None and vitals.dbp is not None and vitals.sbp <= vitals.dbp:
            errors.append("Hemodynamic Paradox: Systolic BP must be greater than Diastolic BP.")
        return len(errors) == 0, errors

class HeartRate:
    @staticmethod
    def fuzzify(v: float) -> Dict[str, float]:
        return {
            "bradycardia_severe": trapmf(v, 0,   0,   40,  50),
            "bradycardia":        trimf (v, 40,  52,  62),
            "normal":             trapmf(v, 58,  62,  98,  102),
            "tachycardia":        trimf (v, 98,  112, 132),
            "tachycardia_severe": trapmf(v, 128, 145, 300, 300),
        }

class SpO2:
    @staticmethod
    def fuzzify(v: float) -> Dict[str, float]:
        return {
            "critical": trapmf(v, 0,  0,  88, 91),
            "low":      trimf (v, 88, 92, 95),
            "normal":   trapmf(v, 93, 95, 100, 100),
        }

class Temperature:
    @staticmethod
    def fuzzify(v: float) -> Dict[str, float]:
        return {
            "hypothermic":  trapmf(v, 0,    31.0, 35.0, 36.1),
            "normal":       trapmf(v, 35.5, 36.1, 37.2, 37.8),
            "febrile":      trimf (v, 37.0, 38.0, 39.5),
            "hyperpyrexia": trapmf(v, 39.0, 40.0, 45.0, 45.0),
        }

class BloodPressure:
    @staticmethod
    def fuzzify(sbp: float, dbp: float) -> Dict[str, float]:
        sys_hypo   = trapmf(sbp, 0,   0,   80,  90)
        sys_normal = trapmf(sbp, 85,  90,  115, 120)
        sys_elev   = trimf (sbp, 118, 122, 130)
        sys_stage1 = trimf (sbp, 128, 135, 142)
        sys_stage2 = trapmf(sbp, 138, 145, 175, 182)
        sys_crisis = trapmf(sbp, 178, 185, 300, 300)

        dia_hypo   = trapmf(dbp, 0,  0,  50,  60)
        dia_normal = trapmf(dbp, 55, 60, 75,  80)
        dia_stage1 = trimf (dbp, 78, 84, 92)
        dia_stage2 = trapmf(dbp, 88, 95, 115, 122)
        dia_crisis = trapmf(dbp, 118, 125, 150, 150)

        return {
            "hypotension":          max(sys_hypo,   dia_hypo),
            "normal":               min(sys_normal, dia_normal),
            "elevated":             sys_elev if dbp < 80 else 0.0,
            "hypertension_stage1":  max(sys_stage1, dia_stage1),
            "hypertension_stage2":  max(sys_stage2, dia_stage2),
            "hypertensive_crisis":  max(sys_crisis, dia_crisis),
        }

class BloodGlucose:
    @staticmethod
    def fuzzify(v: float) -> Dict[str, float]:
        return {
            "hypoglycemia_severe":  trapmf(v, 0,   0,   45,  55),
            "hypoglycemia":         trimf (v, 50,  62,  72),
            "normal":               trapmf(v, 68,  75,  105, 115),
            "prediabetes":          trimf (v, 100, 120, 140),
            "hyperglycemia":        trapmf(v, 135, 150, 240, 252),
            "hyperglycemia_severe": trapmf(v, 248, 260, 600, 600),
        }

@dataclass
class VitalSigns:
    hr:   Optional[float] = None
    spo2: Optional[float] = None
    temp: Optional[float] = None
    sbp:  Optional[float] = None
    dbp:  Optional[float] = None
    bg:   Optional[float] = None

@dataclass
class FuzzyResult:
    risk_score:        float      = 0.0
    risk_label:        str        = "minimal"
    recommendation:    str        = "MONITOR_AT_HOME"
    confidence_score: float      = 0.0
    fired_rules:      List[str]  = field(default_factory=list)
    active_vitals:    Dict[str, str] = field(default_factory=dict)

@dataclass
class ClinicalSummary:
    risk_level:          str
    primary_concern:     str
    active_systems:      List[str]
    active_vitals:       Dict[str, str]
    recommendation:      str
    recommendation_code: str
    confidence:          float
    is_emergency:        bool
    llama_prompt:        str

class MedicalFuzzyEngine:
    def __init__(self, resolution: int = 300):
        self.resolution = resolution
        self.x = np.linspace(0, 100, resolution)

    def _eval_membership(self, term: str, xi: float) -> float:
        shape, *params = RISK_TERMS[term]
        return trimf(xi, *params) if shape == "trimf" else trapmf(xi, *params)

    def _centroid(self, act: Dict[str, float]) -> float:
        agg = np.zeros(self.resolution)
        for term, alpha in act.items():
            if alpha < 0.001:
                continue
            mf = np.array([self._eval_membership(term, xi) for xi in self.x])
            agg = np.maximum(agg, np.minimum(alpha, mf))
        d = agg.sum()
        return float(np.dot(self.x, agg) / d) if d > 1e-9 else DEFAULT_CENTROID_FALLBACK

    def _confidence(self, vs: VitalSigns) -> float:
        weights = {"hr": 0.15, "spo2": 0.25, "temp": 0.15, "bp": 0.25, "bg": 0.20}
        w = 0.0
        if vs.hr   is not None: w += weights["hr"]
        if vs.spo2 is not None: w += weights["spo2"]
        if vs.temp is not None: w += weights["temp"]
        if vs.sbp  is not None and vs.dbp is not None: w += weights["bp"]
        if vs.bg   is not None: w += weights["bg"]
        return round(w * 100, 1)

    def _active_vitals_map(
        self,
        mu_hr: dict, mu_ox: dict, mu_te: dict,
        mu_bp: dict, mu_bg: dict
    ) -> Dict[str, str]:
        result = {}
        THRESHOLD = 0.3

        hr_map = [
            ("bradycardia_severe", "severe bradycardia"),
            ("bradycardia",        "bradycardia"),
            ("tachycardia_severe", "severe tachycardia"),
            ("tachycardia",        "tachycardia"),
            ("normal",             "normal"),
        ]
        for key, label in hr_map:
            if mu_hr.get(key, 0) >= THRESHOLD:
                result["heart_rate"] = label
                break

        ox_map = [
            ("critical", "critically low"),
            ("low",      "low"),
            ("normal",   "normal"),
        ]
        for key, label in ox_map:
            if mu_ox.get(key, 0) >= THRESHOLD:
                result["oxygen"] = label
                break

        te_map = [
            ("hyperpyrexia", "hyperpyrexia"),
            ("febrile",      "fever"),
            ("hypothermic",  "hypothermia"),
            ("normal",       "normal"),
        ]
        for key, label in te_map:
            if mu_te.get(key, 0) >= THRESHOLD:
                result["temperature"] = label
                break

        bp_map = [
            ("hypertensive_crisis", "hypertensive crisis"),
            ("hypertension_stage2", "stage 2 hypertension"),
            ("hypertension_stage1", "stage 1 hypertension"),
            ("hypotension",         "hypotension"),
            ("elevated",            "elevated"),
            ("normal",              "normal"),
        ]
        for key, label in bp_map:
            if mu_bp.get(key, 0) >= THRESHOLD:
                result["blood_pressure"] = label
                break

        bg_map = [
            ("hypoglycemia_severe",  "critically low blood sugar"),
            ("hypoglycemia",         "low blood sugar"),
            ("hyperglycemia_severe", "critically high blood sugar"),
            ("hyperglycemia",        "high blood sugar"),
            ("prediabetes",          "pre-diabetic range"),
            ("normal",               "normal"),
        ]
        for key, label in bg_map:
            if mu_bg.get(key, 0) >= THRESHOLD:
                result["blood_glucose"] = label
                break

        return result

    def _primary_concern(
        self,
        mu_hr: dict, mu_ox: dict, mu_te: dict,
        mu_bp: dict, mu_bg: dict,
        fired_rules: List[str]
    ) -> str:
        candidates = []

        if mu_ox.get("critical", 0) > 0.5:
            candidates.append(("critical_hypoxia", 1.0))
        if mu_bp.get("hypertensive_crisis", 0) > 0.5:
            candidates.append(("hypertensive_crisis", 0.95))
        if mu_te.get("hyperpyrexia", 0) > 0.5:
            candidates.append(("hyperpyrexia", 0.9))
        if mu_bg.get("hypoglycemia_severe", 0) > 0.5:
            candidates.append(("severe_hypoglycemia", 0.9))
        if mu_hr.get("bradycardia_severe", 0) > 0.5:
            candidates.append(("severe_bradycardia", 0.85))
        if mu_hr.get("tachycardia_severe", 0) > 0.5:
            candidates.append(("severe_tachycardia", 0.8))
        if mu_bp.get("hypotension", 0) > 0.5:
            candidates.append(("severe_hypotension", 0.8))
        if mu_bg.get("hyperglycemia_severe", 0) > 0.5:
            candidates.append(("severe_hyperglycemia", 0.75))

        if "Cross_Hypoxic_Hypoperfusion_State" in fired_rules:
            candidates.append(("hypoxic_cardiovascular", 1.0))
        if "Cross_Encephalopathy_Metabolic_Derangement" in fired_rules:
            candidates.append(("cardiometabolic_crisis", 1.0))

        if not candidates:
            return CONCERN_DESCRIPTIONS["within_normal_limits"]

        best_key = max(candidates, key=lambda x: x[1])[0]
        return CONCERN_DESCRIPTIONS.get(best_key, "abnormal vital signs detected")

    def _active_systems(self, fired_rules: List[str]) -> List[str]:
        systems = []
        for category, rules in RULE_CATEGORIES.items():
            if any(r in fired_rules for r in rules):
                systems.append(category)
        return systems if systems else ["general"]

    def _build_llama_prompt(self, summary_data: dict) -> str:
        vitals_text = ", ".join(
            f"{k.replace('_', ' ')}: {v}"
            for k, v in summary_data["active_vitals"].items()
        ) or "no vitals recorded"

        systems_text = ", ".join(summary_data["active_systems"]) or "none"

        prompt = f"""You are Teddy, a friendly home medical assistant. Speak in simple, calm language.

Patient data summary:
- Risk level: {summary_data["risk_level"]}
- Main concern: {summary_data["primary_concern"]}
- Affected body systems: {systems_text}
- Vital signs status: {vitals_text}
- Data completeness: {summary_data["confidence"]}%

Instructions:
1. Write exactly 2-3 sentences addressed to the patient.
2. Mention the main concern briefly without medical jargon.
3. End with this exact recommendation: "{summary_data["recommendation"]}"
4. Do NOT diagnose. Do NOT invent symptoms. Do NOT add information not listed above.
5. If emergency is true ({summary_data["is_emergency"]}), start with "⚠️ Important:".

Response:"""
        return prompt

    def evaluate(self, vs: VitalSigns) -> FuzzyResult:
        is_valid, errors = VitalSignsValidator.validate(vs)
        if not is_valid:
            raise ValueError(f"Validation Failure: {'; '.join(errors)}")

        act = {t: 0.0 for t in RISK_TERMS}
        fired: List[str] = []

        def fire(term: str, alpha: float, weight: float, rule_desc: str):
            wa = alpha * weight
            if wa > 0.01:
                act[term] = probabilistic_or(act[term], wa)
                fired.append(rule_desc)

        mu_hr = HeartRate.fuzzify(vs.hr)       if vs.hr   is not None else {}
        mu_ox = SpO2.fuzzify(vs.spo2)          if vs.spo2 is not None else {}
        mu_te = Temperature.fuzzify(vs.temp)   if vs.temp is not None else {}
        mu_bp = BloodPressure.fuzzify(vs.sbp, vs.dbp) if (vs.sbp is not None and vs.dbp is not None) else {}
        mu_bg = BloodGlucose.fuzzify(vs.bg)    if vs.bg   is not None else {}

        if vs.hr is not None:
            fire("minimal",  mu_hr["normal"],             1.0, "Base_HR_Normal")
            fire("low",      mu_hr["bradycardia"],         0.8, "Base_HR_Brady")
            fire("moderate", mu_hr["tachycardia"],         0.8, "Base_HR_Tachy")
            fire("high",     mu_hr["bradycardia_severe"],  1.0, "Base_HR_Severe_Brady")
            fire("critical", mu_hr["tachycardia_severe"],  1.0, "Base_HR_Severe_Tachy")

        if vs.spo2 is not None:
            fire("minimal",  mu_ox["normal"],   1.0, "Base_SpO2_Normal")
            fire("high",     mu_ox["low"],       1.0, "Base_SpO2_Low")
            fire("critical", mu_ox["critical"],  1.0, "Base_SpO2_Critical")

        if vs.temp is not None:
            fire("minimal",  mu_te["normal"],       1.0, "Base_Temp_Normal")
            fire("moderate", mu_te["febrile"],       0.8, "Base_Temp_Febrile")
            fire("high",     mu_te["hypothermic"],   1.0, "Base_Temp_Hypothermic")
            fire("critical", mu_te["hyperpyrexia"],  1.0, "Base_Temp_Hyperpyrexia")

        if mu_bp:
            fire("minimal",  mu_bp["normal"],               1.0, "Base_BP_Normal")
            fire("low",      mu_bp["elevated"],              0.7, "Base_BP_Elevated")
            fire("moderate", mu_bp["hypertension_stage1"],  0.8, "Base_BP_Stage1")
            fire("high",     mu_bp["hypertension_stage2"],  0.9, "Base_BP_Stage2")
            fire("critical", mu_bp["hypertensive_crisis"],  1.0, "Base_BP_Crisis")
            fire("high",     mu_bp["hypotension"],           1.0, "Base_BP_Hypotension")

        if vs.bg is not None:
            fire("minimal",  mu_bg["normal"],               1.0, "Base_BG_Normal")
            fire("low",      mu_bg["prediabetes"],          0.6, "Base_BG_Prediabetes")
            fire("moderate", mu_bg["hyperglycemia"],        0.8, "Base_BG_Hyperglycemia")
            fire("high",     mu_bg["hyperglycemia_severe"], 1.0, "Base_BG_Severe_Hyperglycemia")
            fire("low",      mu_bg["hypoglycemia"],         0.8, "Base_BG_Hypoglycemia")
            fire("critical", mu_bg["hypoglycemia_severe"],  1.0, "Base_BG_Severe_Hypoglycemia")

        if vs.temp is not None and vs.hr is not None:
            fire("high",     min(mu_te["febrile"],      mu_hr["tachycardia"]),        0.9, "Cross_Systemic_Inflammation_Index")
            fire("critical", min(mu_te["hyperpyrexia"], mu_hr["tachycardia_severe"]), 1.0, "Cross_Hyperpyrexic_Hemodynamic_Stress")

        if vs.spo2 is not None and mu_bp:
            fire("critical", min(mu_ox["critical"], mu_bp["hypotension"]),           1.0, "Cross_Hypoxic_Hypoperfusion_State")
            fire("critical", min(mu_ox["critical"], mu_bp["hypertensive_crisis"]),  1.0, "Cross_Acute_Cerebrovascular_Risk")

        if mu_bp and vs.bg is not None:
            fire("critical", min(mu_bp["hypertensive_crisis"], mu_bg["hyperglycemia_severe"]), 1.0, "Cross_Encephalopathy_Metabolic_Derangement")
            fire("high",     min(mu_bp["hypertension_stage2"], mu_bg["hyperglycemia"]),        0.8, "Cross_Uncontrolled_Cardiometabolic_Syndrome")
            fire("high",     min(mu_bp["hypotension"],         mu_bg["hypoglycemia_severe"]),  0.95,"Cross_Hypoglycemic_Neurogenic_Shock")

        if vs.hr is not None and vs.bg is not None:
            fire("high",     min(mu_hr["tachycardia"],       mu_bg["hypoglycemia_severe"]), 0.85, "Cross_Autonomic_Adrenergic_Activation")
            fire("critical", min(mu_hr["bradycardia_severe"],mu_bg["hypoglycemia_severe"]), 1.0,  "Cross_Neuroglycopenic_Cardiovascular_Depression")

        if vs.spo2 is not None and vs.hr is not None:
            fire("high",     min(mu_ox["low"],      mu_hr["tachycardia"]),        0.85, "Cross_Cardiopulmonary_Hypoxic_Compensation")
            fire("critical", min(mu_ox["critical"], mu_hr["bradycardia_severe"]), 1.0,  "Cross_Decompensated_Respiratory_Failure")

        if vs.temp is not None and mu_bp:
            fire("high", min(mu_te["hypothermic"], mu_bp["hypotension"]),          0.9, "Cross_Core_Hypothermia_Peripheral_Collapse")
            fire("high", min(mu_te["febrile"],     mu_bp["hypertension_stage2"]),  0.8, "Cross_Febrile_Sympathetic_Hyperactivity")

        if vs.spo2 is not None and vs.bg is not None:
            fire("critical", min(mu_ox["critical"], mu_bg["hyperglycemia_severe"]), 0.95, "Cross_Microvascular_Ischemic_Hypoxia")

        if mu_bp and vs.hr is not None:
            fire("critical", min(mu_bp["hypotension"], mu_hr["tachycardia_severe"]), 1.0, "Cross_Decompensated_Cardiogenic_Hypoperfusion")

        score      = self._centroid(act)
        confidence = self._confidence(vs)

        if score < 22:   label, rec_code = "low",      "MONITOR_AT_HOME"
        elif score < 45: label, rec_code = "moderate", "SEE_DOCTOR"
        elif score < 68: label, rec_code = "high",     "VISIT_HOSPITAL"
        else:            label, rec_code = "critical",  "EMERGENCY_NOW"

        active_vitals = self._active_vitals_map(mu_hr, mu_ox, mu_te, mu_bp, mu_bg)

        return FuzzyResult(
            risk_score       = round(score, 1),
            risk_label       = label,
            recommendation   = rec_code,
            confidence_score = confidence,
            fired_rules      = fired,
            active_vitals    = active_vitals,
        )

    def build_clinical_summary(self, vs: VitalSigns) -> ClinicalSummary:
        result = self.evaluate(vs)

        mu_hr = HeartRate.fuzzify(vs.hr)       if vs.hr   is not None else {}
        mu_ox = SpO2.fuzzify(vs.spo2)          if vs.spo2 is not None else {}
        mu_te = Temperature.fuzzify(vs.temp)   if vs.temp is not None else {}
        mu_bp = BloodPressure.fuzzify(vs.sbp, vs.dbp) if (vs.sbp is not None and vs.dbp is not None) else {}
        mu_bg = BloodGlucose.fuzzify(vs.bg)    if vs.bg   is not None else {}

        primary  = self._primary_concern(mu_hr, mu_ox, mu_te, mu_bp, mu_bg, result.fired_rules)
        systems  = self._active_systems(result.fired_rules)
        rec_text = RECOMMENDATION_TEXT[result.recommendation]
        is_emerg = result.risk_label == "critical"

        summary_data = {
            "risk_level":      result.risk_label,
            "primary_concern": primary,
            "active_systems":  systems,
            "active_vitals":   result.active_vitals,
            "recommendation":  rec_text,
            "confidence":      result.confidence_score,
            "is_emergency":    is_emerg,
        }

        return ClinicalSummary(
            risk_level          = result.risk_label,
            primary_concern     = primary,
            active_systems      = systems,
            active_vitals       = result.active_vitals,
            recommendation      = rec_text,
            recommendation_code = result.recommendation,
            confidence          = result.confidence_score,
            is_emergency        = is_emerg,
            llama_prompt        = self._build_llama_prompt(summary_data),
        )
