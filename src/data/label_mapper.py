import pandas as pd

LABEL_MAP: dict[str, str] = {
    "BENIGN": "BENIGN",
    "DDOS-ACK_FRAGMENTATION": "DDOS",
    "DDOS-HTTP_FLOOD": "DDOS",
    "DDOS-ICMP_FLOOD": "DDOS",
    "DDOS-ICMP_FRAGMENTATION": "DDOS",
    "DDOS-PSHACK_FLOOD": "DDOS",
    "DDOS-RSTFINFLOOD": "DDOS",
    "DDOS-SLOWLORIS": "DDOS",
    "DDOS-SYNONYMOUSIP_FLOOD": "DDOS",
    "DDOS-SYN_FLOOD": "DDOS",
    "DDOS-TCP_FLOOD": "DDOS",
    "DDOS-UDP_FLOOD": "DDOS",
    "DDOS-UDP_FRAGMENTATION": "DDOS",
    "DICTIONARYBRUTEFORCE": "CREDENTIAL_ATTACK",
    "DNS_SPOOFING": "NETWORK_INTRUSION",
    "DOS-HTTP_FLOOD": "DOS",
    "DOS-SYN_FLOOD": "DOS",
    "DOS-TCP_FLOOD": "DOS",
    "DOS-UDP_FLOOD": "DOS",
    "MIRAI-GREETH_FLOOD": "MIRAI",
    "MIRAI-GREIP_FLOOD": "MIRAI",
    "MIRAI-UDPPLAIN": "MIRAI",
    "MITM-ARPSPOOFING": "NETWORK_INTRUSION",
    "RECON-HOSTDISCOVERY": "RECON",
    "RECON-OSSCAN": "RECON",
    "RECON-PINGSWEEP": "RECON",
    "RECON-PORTSCAN": "RECON",
    "SQLINJECTION": "WEB_ATTACK",
    "COMMANDINJECTION": "WEB_ATTACK",
    "XSS": "WEB_ATTACK",
    "UPLOADING_ATTACK": "WEB_ATTACK",
    "BACKDOOR_MALWARE": "MALWARE",
    "BROWSERHIJACKING": "MALWARE",
    "VULNERABILITYSCAN": "MALWARE",
}

LABEL_MAP_FLOOD: dict[str, str] = {
    "BENIGN": "BENIGN",
    "DDOS-ACK_FRAGMENTATION": "FLOOD",
    "DDOS-HTTP_FLOOD": "FLOOD",
    "DDOS-ICMP_FLOOD": "FLOOD",
    "DDOS-ICMP_FRAGMENTATION": "FLOOD",
    "DDOS-PSHACK_FLOOD": "FLOOD",
    "DDOS-RSTFINFLOOD": "FLOOD",
    "DDOS-SLOWLORIS": "FLOOD",
    "DDOS-SYNONYMOUSIP_FLOOD": "FLOOD",
    "DDOS-SYN_FLOOD": "FLOOD",
    "DDOS-TCP_FLOOD": "FLOOD",
    "DDOS-UDP_FLOOD": "FLOOD",
    "DDOS-UDP_FRAGMENTATION": "FLOOD",
    "DICTIONARYBRUTEFORCE": "CREDENTIAL_ATTACK",
    "DNS_SPOOFING": "NETWORK_INTRUSION",
    "DOS-HTTP_FLOOD": "FLOOD",
    "DOS-SYN_FLOOD": "FLOOD",
    "DOS-TCP_FLOOD": "FLOOD",
    "DOS-UDP_FLOOD": "FLOOD",
    "MIRAI-GREETH_FLOOD": "MIRAI",
    "MIRAI-GREIP_FLOOD": "MIRAI",
    "MIRAI-UDPPLAIN": "MIRAI",
    "MITM-ARPSPOOFING": "NETWORK_INTRUSION",
    "RECON-HOSTDISCOVERY": "RECON",
    "RECON-OSSCAN": "RECON",
    "RECON-PINGSWEEP": "RECON",
    "RECON-PORTSCAN": "RECON",
    "SQLINJECTION": "WEB_ATTACK",
    "COMMANDINJECTION": "WEB_ATTACK",
    "XSS": "WEB_ATTACK",
    "UPLOADING_ATTACK": "WEB_ATTACK",
    "BACKDOOR_MALWARE": "MALWARE",
    "BROWSERHIJACKING": "MALWARE",
    "VULNERABILITYSCAN": "MALWARE",
}

FAMILY_CLASSES: list[str] = sorted(set(LABEL_MAP.values()))
FLOOD_CLASSES: list[str] = sorted(set(LABEL_MAP_FLOOD.values()))

_REGISTRY: dict[str, dict[str, str]] = {
    "family": LABEL_MAP,
    "flood": LABEL_MAP_FLOOD,
}


def map_labels(y: pd.Series, label_map: dict[str, str] = LABEL_MAP) -> pd.Series:
    mapped = y.map(label_map)
    unknown = y[mapped.isna()].unique().tolist()
    if unknown:
        raise ValueError(f"Labels not in label_map: {unknown}")
    return mapped.astype("object")


def resolve_map(name: str) -> dict[str, str]:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown label_map '{name}'. Choose from: {list(_REGISTRY)}")
    return _REGISTRY[name]
