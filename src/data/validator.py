import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema, Check

FEATURE_COLUMNS: list[str] = [
    "Header_Length",
    "Protocol Type",
    "Time_To_Live",
    "Rate",
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "psh_flag_number",
    "ack_flag_number",
    "ece_flag_number",
    "cwr_flag_number",
    "ack_count",
    "syn_count",
    "fin_count",
    "rst_count",
    "HTTP",
    "HTTPS",
    "DNS",
    "Telnet",
    "SMTP",
    "SSH",
    "IRC",
    "TCP",
    "UDP",
    "DHCP",
    "ARP",
    "ICMP",
    "IGMP",
    "IPv",
    "LLC",
    "Tot sum",
    "Min",
    "Max",
    "AVG",
    "Std",
    "Tot size",
    "IAT",
    "Number",
    "Variance",
]

LABEL_COLUMN = "Label"

VALID_LABELS: frozenset[str] = frozenset({
    "BENIGN",
    "DDOS-ACK_FRAGMENTATION",
    "DDOS-HTTP_FLOOD",
    "DDOS-ICMP_FLOOD",
    "DDOS-ICMP_FRAGMENTATION",
    "DDOS-PSHACK_FLOOD",
    "DDOS-RSTFINFLOOD",
    "DDOS-SLOWLORIS",
    "DDOS-SYN_FLOOD",
    "DDOS-SYNONYMOUSIP_FLOOD",
    "DDOS-TCP_FLOOD",
    "DDOS-UDP_FLOOD",
    "DDOS-UDP_FRAGMENTATION",
    "DOS-HTTP_FLOOD",
    "DOS-SYN_FLOOD",
    "DOS-TCP_FLOOD",
    "DOS-UDP_FLOOD",
    "MIRAI-GREETH_FLOOD",
    "MIRAI-GREIP_FLOOD",
    "MIRAI-UDPPLAIN",
    "RECON-HOSTDISCOVERY",
    "RECON-OSSCAN",
    "RECON-PINGSWEEP",
    "RECON-PORTSCAN",
    "VULNERABILITYSCAN",
    "DNS_SPOOFING",
    "MITM-ARPSPOOFING",
    "DICTIONARYBRUTEFORCE",
    "BACKDOOR_MALWARE",
    "BROWSERHIJACKING",
    "COMMANDINJECTION",
    "SQLINJECTION",
    "UPLOADING_ATTACK",
    "XSS",
})


def _build_feature_schema(nullable: bool = False) -> DataFrameSchema:
    columns = {
        feat: Column(float, nullable=nullable, coerce=True)
        for feat in FEATURE_COLUMNS
    }
    columns[LABEL_COLUMN] = Column(
        str,
        nullable=False,
        coerce=False,
        checks=Check.isin(VALID_LABELS),
    )
    return DataFrameSchema(columns=columns, strict=False)


_RAW_SCHEMA = _build_feature_schema(nullable=False)


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    return _RAW_SCHEMA.validate(df)


def validate_features_only(df: pd.DataFrame) -> pd.DataFrame:
    feature_only_schema = DataFrameSchema(
        columns={feat: Column(float, nullable=False, coerce=True) for feat in FEATURE_COLUMNS},
        strict=False,
    )
    return feature_only_schema.validate(df)
