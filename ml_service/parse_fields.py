# ml_service/parse_fields.py
# Nâng cấp parser: hỗ trợ nhiều chỉ số + chuẩn hóa đơn vị + boolean mapping

import sys, json, re, datetime

# ==================== TỪ ĐIỂN LABEL ====================
FIELD_ALIASES = {
    "Glucose": [r"glucose", r"đường\s*huyết", r"đh\s*mao\s*mạch", r"avg[_\s]*glucose"],
    "RestingBP": [r"huyết\s*áp", r"huyet\s*ap", r"resting\s*bp", r"\bbp\b", r"blood\s*pressure"],
    "Cholesterol": [r"cholesterol", r"cholesterol\s*toàn\s*phần"],
    "BMI": [r"\bbmi\b", r"chỉ\s*số\s*khối\s*cơ\s*thể"],
    "Age": [r"\btuổi\b", r"\btuoi\b", r"\bage\b", r"n[ăa]m\s*sinh", r"sinh\s*n[ăa]m"],
    "Gender": [r"giới\s*tính", r"gioi\s*tinh", r"\bsex\b", r"gender"],

    # Gan
    "total_bilirubin": [r"bilirubin\s*toàn\s*phần", r"tot(?:al)?\s*bilirubin", r"total\s*bilirubin"],
    "direct_bilirubin": [r"bilirubin\s*trực\s*tiếp", r"direct\s*bilirubin"],
    "alkaline_phosphotase": [r"alkaline\s*phosphat", r"alk\s*phos"],
    "alamine_aminotransferase": [r"\balt\b", r"sgpt", r"alanine\s*aminotransferase", r"alamine[_\s]*aminotransferase"],
    "aspartate_aminotransferase": [r"\bast\b", r"sgot", r"aspartate\s*aminotransferase", r"aspartate[_\s]*aminotransferase"],
    "total_proteins": [r"protein\s*tổng", r"total\s*proteins"],
    "albumin": [r"\balbumin\b"],
    "albumin_and_globulin_ratio": [r"tỉ\s*lệ\s*a/g", r"albumin\s*globulin", r"a/g\s*ratio"],

    # Thận
    "sc": [r"creatinin[e]?", r"serum\s*creatinine", r"\bsc\b"],
    "bu": [r"\bure\b", r"blood\s*urea", r"\bbu\b", r"ure\s*máu"],
    "sg": [r"tỉ\s*trọng\s*nước\s*tiểu", r"specific\s*gravity", r"\bsg\b"],
    "pc": [r"tế\s*bào\s*biểu\s*mô", r"pus\s*cells"],
    "pcc": [r"pus\s*cell\s*clumps"],
    "ba": [r"vi\s*khuẩn", r"bacteria"],
    "sod": [r"\bsodium\b", r"natri", r"\bsod\b"],
    "pot": [r"\bpot\b", r"potassium", r"kali"],
    "hemo": [r"hemoglobin", r"\bhgb\b", r"\bhb\b"],
    "pcv": [r"packed\s*cell\s*volume", r"\bhct\b", r"hematocrit"],
    "wc": [r"white\s*cells", r"bạch\s*cầu", r"\bwbc\b", r"white\s*blood\s*cells?"],
    "rc": [r"red\s*cells", r"hồng\s*cầu", r"\brbc\b", r"red\s*blood\s*cells?"], 
    "htn": [r"tăng\s*huyết\s*áp", r"hypertension", r"\bhtn\b"],
    "dm": [r"tiểu\s*đường", r"diabetes"],
    "cad": [r"mạch\s*vành", r"coronary\s*artery\s*disease"],
    "appet": [r"ăn\s*uống", r"appetite"],
    "pe": [r"phù", r"edema"],
    "ane": [r"thiếu\s*máu", r"anemia"],

    # Huyết học (CBC nâng cao)
    "mcv": [r"\bmcv\b", r"mean\s*corpuscular\s*volume"],
    "mch": [r"\bmch\b", r"mean\s*corpuscular\s*hemoglobin"],
    "mchc": [r"\bmchc\b", r"mean\s*corpuscular\s*hemoglobin\s*concentration"],
    "plt": [r"\bplt\b", r"platelets?", r"tiểu\s*cầu"],
    "pdw": [r"\bpdw\b", r"platelet\s*distribution\s*width"],
    "pct": [r"\bpct\b", r"platelet\s*crit"],
    "lymp": [r"\blym%?\b", r"lymphocytes?\s*%"],
    "neutp": [r"\bneut%?\b", r"neutrophils?\s*%"],
    "lymn": [r"\blym#?\b", r"lymphocytes?\s*(count|absolute)"],
    "neutn": [r"\bneut#?\b", r"neutrophils?\s*(count|absolute)"],

    # Khác
    "smoking_status": [r"hút\s*thuốc", r"smoking"],
    "work_type": [r"nghề\s*nghiệp", r"work\s*type"],
    "Residence_type": [r"nơi\s*ở", r"residence"],
    "ever_married": [r"hôn\s*nhân", r"ever\s*married"],
    "heart_disease": [r"bệnh\s*tim", r"heart\s*disease"],
}

# ==================== CHUẨN HÓA GIÁ TRỊ ====================
def normalize_value(field, value, unit_hint=None):
    try:
        v = float(str(value).replace(",", "."))
    except:
        return None, None

    unit_hint = (unit_hint or "").lower()

    if field == "Glucose":
        if "mmol" in unit_hint:
            return round(v * 18.0, 2), "mg/dL"
        return round(v, 2), "mg/dL"

    if field in ("RestingBP",):
        return round(v, 2), "mmHg"

    if field in ("Cholesterol", "total_bilirubin", "direct_bilirubin"):
        return round(v, 2), "mg/dL"

    if field in ("sc", "bu"):
        return round(v, 2), "mg/dL"

    if field in ("sod", "pot"):
        return round(v, 2), "mEq/L"

    if field in ("hemo", "hgb"):
        return round(v, 2), "g/dL"

    if field in ("pcv", "hct"):
        return round(v, 2), "%"

    # CBC chỉ số dạng số, giữ nguyên đơn vị
    if field in ("wc", "rc", "mcv", "mch", "mchc", "plt", "pdw", "pct", "lymp", "neutp", "lymn", "neutn", "Age", "BMI", "albumin", "albumin_and_globulin_ratio"):
        return round(v, 2), None

    return round(v, 2), unit_hint or None

# ==================== BOOLEAN PARSER ====================
BOOL_TRUE = ["yes", "y", "có", "co", "present", "1", "true"]
BOOL_FALSE = ["no", "n", "không", "khong", "notpresent", "0", "false"]

def parse_boolean(val):
    if val is None: return None
    val = str(val).strip().lower()
    if val in BOOL_TRUE: return 1
    if val in BOOL_FALSE: return 0
    return None

# ==================== MAIN PARSER ====================
def map_label_to_field(label):
    lab = label.lower().strip()
    for field, patterns in FIELD_ALIASES.items():
        for pat in patterns:
            if re.search(pat, lab, flags=re.I):
                return field
    return None

def parse_text(text):
    fields = {}
    warnings = []
    text_norm = text.replace(",", ".")

    # ==== Parse metadata (không số) trước ====
    # Họ tên
    m_name = re.search(r"(họ\s*tên|họ\s*và\s*tên|tên|name)\s*[:\-]\s*(?P<name>[A-ZÀÁÂÃÄÅĀĂĄÆÇĆČĎĐÈÉÊËĒĖĘÌÍÎÏĪĮŁÑÒÓÔÕÖŌŐØÙÚÛÜŪŮŰŸÝÞĀĂẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼỀỀỂỄỆÌÍĨỈỊÒÓÕỎỌỐỒỔỖỘỚỜỞỠỢÙÚŨỦỤỨỪỬỮỰỲÝỶỸỴĐ][^\n]{1,60})", text_norm, flags=re.I)
    if m_name:
        fields["PatientName"] = m_name.group("name").strip()

    # MRN / Mã bệnh án
    m_mrn = re.search(r"(mrn|mã\s*(bn|bệnh\s*án)|ma\s*bn)\s*[:\-]?\s*(?P<mrn>[A-Za-z0-9\-_\/]{2,30})", text_norm, flags=re.I)
    if m_mrn:
        fields["MRN"] = m_mrn.group("mrn").strip()

    # DOB (dd/mm/yyyy hoặc dd-mm-yyyy)
    m_dob = re.search(r"(ngày\s*sinh|dob)\s*[:\-]?\s*(?P<d>\d{1,2})[\/\-](?P<m>\d{1,2})[\/\-](?P<y>\d{2,4})", text_norm, flags=re.I)
    if m_dob:
        d = int(m_dob.group("d"))
        mth = int(m_dob.group("m"))
        y = int(m_dob.group("y"))
        if y < 100:
            y = 2000 + y if y < 50 else 1900 + y
        try:
            dob_iso = datetime.date(y, mth, d).isoformat()
            fields["DOB"] = dob_iso
        except Exception:
            pass
    
    value_pattern = r'(?P<value>[0-9]+(?:[.,][0-9]+)?(?:/[0-9]+(?:[.,][0-9]+)?)?)'
    unit_pattern  = r'(?P<unit>[a-zA-Z0-9µ/%^·x-]+)?'
    pair_patterns = [
        re.compile(rf'(?P<label>[^\n:]+?)\s*[:\-]\s*{value_pattern}\s*{unit_pattern}', flags=re.I),
        re.compile(rf'(?P<label>[a-zA-Z0-9_().%ộếàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ\s-]+?)\s+{value_pattern}\s*{unit_pattern}', flags=re.I),
    ]

    lines = text_norm.split('\n')
    for line in lines:
        line = line.strip()
        if not line:
            continue

        for pat in pair_patterns:
            for m in pat.finditer(line):
                label = (m.group('label') or '').strip(" :-\t")
                raw_val = (m.group('value') or '').strip()
                unit = (m.group('unit') or '').strip()

                field = map_label_to_field(label)
                if not field:
                    continue
                if field in fields:
                    continue

                # Handle blood pressure style "120/80" -> take systolic
                val_for_parse = raw_val
                if '/' in raw_val:
                    parts = raw_val.split('/')
                    if len(parts) >= 2:
                        val_for_parse = parts[0]

                # Convert year of birth to Age if detected
                if field == "Age":
                    try:
                        maybe_year = float(str(val_for_parse).replace(",", "."))
                    except Exception:
                        maybe_year = None
                    if maybe_year and maybe_year > 1900:
                        current_year = datetime.datetime.now().year
                        age_calc = current_year - int(maybe_year)
                        if 0 < age_calc < 130:
                            val_for_parse = age_calc

                norm_val, out_unit = normalize_value(field, val_for_parse, unit)
                if norm_val is not None:
                    fields[field] = norm_val

        # Age dạng số trước nhãn: "52 tuoi" hoặc "52 tuổi"
        if "Age" not in fields:
            m_age_rev = re.search(r'\b(?P<val>[0-9]{1,3})\s*(tuoi|tuổi|age)\b', line, flags=re.I)
            if m_age_rev:
                val_for_parse = m_age_rev.group('val')
                norm_val, _ = normalize_value("Age", val_for_parse, None)
                if norm_val is not None:
                    fields["Age"] = norm_val

    # Nếu chưa có tuổi, thử bắt năm sinh/ngày sinh (dd/mm/yyyy)
    if "Age" not in fields:
        year_match = re.search(r"(sinh\s*n[ăa]m|n[ăa]m\s*sinh)[^\d]{0,6}(?P<year>19[0-9]{2}|20[0-4][0-9])", text_norm, flags=re.I)
        if year_match:
            year = int(year_match.group("year"))
            age_calc = datetime.datetime.now().year - year
            if 0 < age_calc < 130:
                fields["Age"] = age_calc
        else:
            dob_match = re.search(r"(ngày\s*sinh|dob)[^\d]{0,6}(?P<d>\d{1,2})[\/\-](?P<m>\d{1,2})[\/\-](?P<y>\d{2,4})", text_norm, flags=re.I)
            if dob_match:
                y = int(dob_match.group("y"))
                # Chuẩn hóa năm 2 chữ số
                if y < 100:
                    y = 2000 + y if y < 50 else 1900 + y
                age_calc = datetime.datetime.now().year - y
                if 0 < age_calc < 130:
                    fields["Age"] = age_calc
                # Lưu DOB nếu chưa có
                if "DOB" not in fields:
                    try:
                        mth = int(dob_match.group("m"))
                        d = int(dob_match.group("d"))
                        fields["DOB"] = datetime.date(y, mth, d).isoformat()
                    except Exception:
                        pass
    
    # Fallback: tìm "52y", "52 yrs", "52 years old"
    if "Age" not in fields:
        age_match = re.search(r"\b(?P<val>[1-9][0-9]{0,2})\s*(y/o|yo|yrs?|years?|tuoi|tuổi)\b", text_norm, flags=re.I)
        if age_match:
            try:
                val = float(age_match.group("val"))
                if 0 < val < 130:
                    fields["Age"] = round(val, 2)
            except Exception:
                pass

    # Boolean (có/không) - search by Vietnamese labels
    boolean_mappings = {
        "htn": [r"tăng\s*huyết\s*áp", r"hypertension"],
        "dm": [r"tiểu\s*đường", r"diabetes"],
        "cad": [r"bệnh\s*mạch\s*vành", r"coronary"],
        "pe": [r"phù", r"edema"],
        "ane": [r"thiếu\s*máu", r"anemia"],
        "pc": [r"tế\s*bào\s*biểu\s*mô", r"pus\s*cells"],
        "pcc": [r"pus\s*cell\s*clumps"],
        "ba": [r"vi\s*khuẩn", r"bacteria"],
        "appet": [r"ăn\s*uống", r"appetite"],
        "ever_married": [r"hôn\s*nhân", r"ever\s*married"],
        "heart_disease": [r"bệnh\s*tim", r"heart\s*disease"],
        "smoking_status": [r"hút\s*thuốc", r"smoking"],
    }
    
    for field, patterns in boolean_mappings.items():
        if field not in fields:
            for pat in patterns:
                # Try to find "Label: Value" format
                m = re.search(rf"({pat})\s*[:\-]?\s*(\w+)", text_norm, flags=re.I)
                if m:
                    b = parse_boolean(m.group(2))
                    if b is not None:
                        fields[field] = b
                        break

    # Heuristic: giới tính
    if "Gender" not in fields:
        # Ưu tiên nữ trước để tránh khớp 'male' trong 'female'
        if re.search(r"\bfemale\b|\bn[ữu]\b|\bnu\b|\bF\b", text_norm, flags=re.I):
            fields["Gender"] = 0
        elif re.search(r"\bmale\b|\bnam\b|\bM\b", text_norm, flags=re.I):
            fields["Gender"] = 1

    # Cảnh báo
    if "Glucose" in fields and fields["Glucose"] < 40:
        warnings.append("Glucose quá thấp, kiểm tra đơn vị/giá trị.")
    if "RestingBP" in fields and fields["RestingBP"] < 60:
        warnings.append("Huyết áp thấp bất thường, kiểm tra giá trị.")
    if "hemo" in fields and fields["hemo"] < 5:
        warnings.append("Hemoglobin rất thấp, có thể thiếu máu nặng.")

    return fields, warnings

def main():
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw)
    except Exception as e:
        sys.stderr.write(f"JSON parse error: {e}\n")
        payload = {}
    text = payload.get("text") or ""
    
    # Debug: log input text
    sys.stderr.write(f"=== PARSE INPUT ===\n{text[:500]}\n==================\n")
    
    fields, warns = parse_text(text)
    
    # Debug: log parsed fields
    sys.stderr.write(f"=== PARSED FIELDS ===\n{json.dumps(fields, indent=2)}\n==================\n")
    
    sys.stdout.write(json.dumps({"fields": fields, "warnings": warns}))

if __name__ == "__main__":
    main()
