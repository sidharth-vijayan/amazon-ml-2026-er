import pandas as pd

from ber.normalize import (
    normalize_records,
    norm_addr,
    norm_name,
)


def test_private_limited_names_have_same_core():
    a = norm_name("Svl Tubes Pvt")
    b = norm_name("Svl Tubes Pvt Ltd.")

    assert a[1] == b[1]
    assert a[1] == "svl tubes"


def test_website_matches_normal_name():
    website = norm_name("orthopedicsafehealth.com")
    normal = norm_name("Orthopedic Safe-Health LLC")

    assert website[3] == normal[3]


def test_handle_is_detected_as_web():
    result = norm_name("@jexfirst")

    assert result[5] == 1
    assert result[3] == "jexfirst"


def test_hash_handle_is_detected_as_web():
    result = norm_name("#murrayunited")

    assert result[5] == 1
    assert result[3] == "murrayunited"


def test_website_www_prefix():
    result = norm_name("www.bestinfotech.com")

    assert result[5] == 1
    assert result[3] == "bestinfotech"


def test_indian_script_devanagari():
    result = norm_name("बेस्ट इंफोटेक लिमिटेड")

    assert result[1] == "best infotech"
    assert result[6] == "DEVANAGARI"


def test_common_native_legal_word():
    result = norm_name("बेस्ट इंफोटेक लिमिटेड")

    assert "ltd" in result[2]


def test_french_legal_form():
    result = norm_name("Entreprise Exemple SARL")

    assert result[2] == "sarl"
    assert result[1] == "entreprise exemple"


def test_accent_removal():
    result = norm_name("Córporation Fócus")

    assert result[0] == "corp focus"
    assert result[1] == "focus"
    assert result[2] == "corp"


def test_rename_note():
    result = norm_name(
        "Irisyn One formerly: Tirth Resources Private"
    )

    assert result[0] == "irisyn one"
    assert result[4] == "tirth resources"


def test_address_numbers_leading_zero():
    result = norm_addr("Flat No.-053")

    assert result[2] == "53"


def test_address_mixed_number():
    result = norm_addr("10018C Main Street")

    assert result[2] == "10018"


def test_address_house_prefix():
    result = norm_addr("H.No.-1504, Main Road")

    assert result[2] == "1504"
    assert result[5] == "1504"


def test_us_state_name_and_code():
    a = norm_addr("920 STINOCHER SAINT, SOLN, IA")
    b = norm_addr("920 Stinocher St, Solon, Iowa")

    assert a[4] == "IA"
    assert b[4] == "IA"
    assert a[2] == b[2]


def test_city_alias():
    result = norm_addr(
        "100 MG Road, Bangalore, Karnataka"
    )

    assert result[3] == "bengaluru"
    assert result[4] == "KA"


def test_french_street_abbreviation():
    result = norm_addr(
        "12 rue de la Paix, Paris"
    )

    assert "rue" in result[0]


def test_null_address_values_are_removed():
    result = norm_addr(
        "123 Main Street null <NULL> None"
    )

    assert "null" not in result[0]
    assert "<null>" not in result[0]
    assert "none" not in result[0]


def test_dataframe_contract():
    records = pd.DataFrame(
        {
            "name_raw": [
                "Svl Tubes Pvt Ltd."
            ],
            "addr_raw": [
                "Flat No.-053, Main Road, Pune, MH"
            ],
        }
    )

    result = normalize_records(
        records,
        workers=1,
        step=10,
    )

    required = {
        "name_norm",
        "name_core",
        "legal_form",
        "addr_norm",
        "postcode",
        "addr_numbers",
        "city",
        "state",
        "script",
        "name_compact",
        "name_alt",
        "is_web",
        "house_number",
    }

    assert required.issubset(result.columns)
    assert result.loc[0, "name_core"] == "svl tubes"
    assert result.loc[0, "addr_numbers"] == "53"