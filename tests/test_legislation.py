from hybrid_rag.legislation import split_sections

PAD = " This synthetic sentence pads the section so it is longer than a table-of-contents entry."

SAMPLE = """Example Safety Regulations 2000
ARRANGEMENT OF REGULATIONS

1.  Citation
This regulation names the instrument. It is a synthetic example written for tests.@@

2.—(1) In these Regulations, "worker" means a person who carries out work.@@
(a) first item;
(b) second item.

3.  Fall protection
A guardrail shall be provided where a person may fall more than 2 metres.@@

3A.  Extra rule
An additional synthetic rule inserted after regulation 3.@@

FIRST SCHEDULE
1.  Forms
A synthetic schedule entry that restarts numbering.@@
""".replace("@@", PAD)


def test_splits_into_expected_sections():
    labels = [l for l, _ in split_sections(SAMPLE)]
    assert labels == ["front", "1", "2", "3", "3A"]


def test_section_text_contains_its_body_only():
    d = dict(split_sections(SAMPLE))
    assert "guardrail" in d["3"] and "guardrail" not in d["2"]
    assert "restarts numbering" not in d["3A"]  # schedules are excluded


def test_numbered_list_items_do_not_split_when_numbers_go_backwards():
    text = (
        "5.  Rule@@\nSee list:\n1. alpha item long enough to matter\n2. beta item\n6.  Next rule@@\nbody text"
    ).replace("@@", PAD)
    labels = [l for l, _ in split_sections(text)]
    assert labels == ["5", "6"]


def test_long_section_is_cut_into_parts():
    text = "7.  Long\n" + "\n\n".join(["sentence " * 40] * 12)
    labels = [l for l, _ in split_sections(text, max_chars=600, overlap=50)]
    assert labels[0] == "7-p1" and len(labels) > 2


TOC_SAMPLE = """Example Regulations 2000
ARRANGEMENT OF REGULATIONS
PART I
1. Citation
2. Definitions
3. Application
4. Duties
Informal Consolidation
PART I

Citation

1.  These Regulations may be cited as the Example Regulations 2000 and apply to all construction worksites.

Definitions

2.  In these Regulations, unless the context otherwise requires, "worksite" means any place of work.

Application

3.  These Regulations apply to every occupier and every employer carrying out construction work at a worksite.

Duties

4.  Every employer shall ensure that every worker is trained before starting any work at a worksite.
"""


def test_table_of_contents_is_dropped_and_headings_are_attached():
    d = dict(split_sections(TOC_SAMPLE))
    assert [l for l in d if l != "front"] == ["1", "2", "3", "4"]
    assert d["1"].startswith("Citation") and "may be cited" in d["1"]
    assert not any(len(t) < 40 for l, t in d.items() if l != "front")


def test_tail_material_is_cut():
    text = TOC_SAMPLE + "\nLEGISLATIVE HISTORY\nAbbreviations and a long amendment table\n" * 1
    assert all("amendment table" not in t for _, t in split_sections(text * 1))


def test_no_headers_returns_single_front_passage():
    assert split_sections("just some prose without numbering") == [("front", "just some prose without numbering")]
    assert split_sections("   ") == []


def test_heading_ending_in_etc_and_wrapped_headings():
    text = (
        "1.  First rule." + PAD + "\n\nAlteration of machinery, equipment, etc.\n\n2.  Second rule." + PAD + "\n"
        "Suspended scaffolds raised or lowered by climbers,\nwinches or powered device\n3.  Third rule." + PAD + "\n"
    )
    d = dict(split_sections(text))
    assert d["2"].startswith("Alteration of machinery") and "Alteration" not in d["1"]
    assert d["3"].startswith("Suspended scaffolds") and "Suspended" not in d["2"]
