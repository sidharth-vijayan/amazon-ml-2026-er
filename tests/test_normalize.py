from ber.normalize import norm_name, norm_addr


def test_french_legal_and_address_variants():
    """Test French legal-form and address variants normalize consistently."""
    assert norm_name("Etablissements Exemple")[1] == norm_name("Ets Exemple")[1]
    assert norm_name("Compagnie Exemple")[1] == norm_name("Cie Exemple")[1]
    assert norm_name("Societe Exemple")[1] == norm_name("Ste Exemple")[1]
    assert norm_name("Groupe Exemple")[1] == norm_name("Grp Exemple")[1]

    assert norm_addr("12 bis Rue de Paris")[0].split() == norm_addr("12 Rue de Paris")[0].split()
    assert norm_addr("12 ter Rue de Paris")[0].split() == norm_addr("12 Rue de Paris")[0].split()