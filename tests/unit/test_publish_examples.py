"""P7-T4: which recordings may stand on the species pages."""

from birdsound_ml.data.manifest import load_recordings
from birdsound_ml.data.publish_examples import choose_examples
from birdsound_ml.data.species import load_species


def test_every_species_has_a_clear_example_with_a_suitable_license() -> None:
    examples = choose_examples(load_recordings())
    assert set(examples["species_code"]) == {s.code for s in load_species()}
    assert not examples["license"].str.contains("ND").any()
    assert (examples["quality"] == "A").all()
    assert examples[["recordist", "url", "license_url"]].notna().all(axis=None)
