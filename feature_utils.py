import re
import pandas as pd


def extract_number(text):
    if pd.isna(text):
        return None
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(text))
    return float(match.group(1)) if match else None


def cpu_family(text):
    text = str(text).lower()
    if "ryzen" in text:
        return "AMD Ryzen"
    if "intel core i9" in text or re.search(r"\bi9\b", text):
        return "Intel Core i9"
    if "intel core i7" in text or re.search(r"\bi7\b", text):
        return "Intel Core i7"
    if "intel core i5" in text or re.search(r"\bi5\b", text):
        return "Intel Core i5"
    if "intel core i3" in text or re.search(r"\bi3\b", text):
        return "Intel Core i3"
    if "celeron" in text:
        return "Intel Celeron"
    if "pentium" in text:
        return "Intel Pentium"
    if "atom" in text:
        return "Intel Atom"
    if "intel core m" in text or re.search(r"\bm \b", text):
        return "Intel Core M"
    return "Other"


def gpu_tier(text):
    text = str(text).lower()
    if "rtx" in text:
        return "Nvidia RTX"
    if "gtx" in text:
        return "Nvidia GTX"
    if "geforce mx" in text or "mx" in text:
        return "Nvidia MX"
    if "quadro" in text:
        return "Nvidia Quadro"
    if "intel iris" in text or "intel hd" in text or "intel uhd" in text:
        return "Intel Integrated"
    if "radeon rx" in text or "radeon pro" in text or "radeon" in text:
        return "AMD Radeon"
    if "amd" in text and "radeon" not in text:
        return "AMD Integrated"
    return "Other"


def storage_type(text):
    text = str(text).lower()
    if "ssd" in text or "nvme" in text or "flash" in text:
        return "SSD"
    if "hdd" in text:
        return "HDD"
    return "Other"


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Ram"] = df["Ram"].apply(extract_number)
    df["Weight"] = df["Weight"].apply(extract_number)
    df["Memory"] = df["Memory"].apply(extract_number)

    if "StorageType" not in df.columns:
        df["StorageType"] = df["Memory"].astype(str).apply(storage_type)

    df["CpuFamily"] = df["Cpu"].apply(cpu_family)
    df["GpuFamily"] = df["Gpu"].apply(gpu_tier)

    return df[
        [
            "Company",
            "TypeName",
            "CpuFamily",
            "GpuFamily",
            "StorageType",
            "Ram",
            "Memory",
            "Weight",
        ]
    ]
