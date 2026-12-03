"""Tests for the installer of the Colab runtime; nothing is installed here."""

from pe_rag import colab


def test_installed_lists_the_packages_of_this_environment():
    packages = colab.installed()
    assert "numpy" in packages
    assert "python-dotenv" in packages  # names are lower case with hyphens
    assert packages["pe-rag"] == "1.0.0"


def test_a_package_listed_twice_keeps_its_first_entry_as_pip_does(monkeypatch):
    # Colab of December 2026 lists numpy twice: a leftover entry 1.26.4 first, then 2.4.6.
    # pip sees the first entry, so the constraint file must name that version.
    class Entry:
        def __init__(self, name, version):
            self.metadata = {"Name": name}
            self.version = version

    entries = [Entry("numpy", "1.26.4"), Entry("numpy", "2.4.6"), Entry("Pillow", "11.3.0")]
    monkeypatch.setattr(colab.metadata, "distributions", lambda: iter(entries))
    assert colab.installed() == {"numpy": "1.26.4", "pillow": "11.3.0"}


def test_constraints_pin_plain_versions_and_skip_the_rest():
    packages = {
        "numpy": "2.1.3",
        "torch": "2.11.0+cpu",
        "odd": "1.0 (custom build)",
        "bad name": "1.0",
        "pe-rag": "1.0.0",
    }
    lines = colab.write_constraints(packages).read_text().split()
    assert lines == ["numpy==2.1.3", "torch==2.11.0+cpu"]


def test_install_packages_does_nothing_when_everything_is_in_place(capsys, monkeypatch):
    monkeypatch.setattr(
        colab, "_pip", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError)
    )
    assert colab.install_packages() == []
    assert "nothing to install" in capsys.readouterr().out


def test_the_report_names_added_and_changed_packages(capsys):
    before = {"numpy": "2.1.3", "pillow": "11.3.0"}
    after = {"numpy": "2.1.3", "pillow": "13.0.0", "pypdf": "7.2.0"}
    assert colab._report(before, after) == ["pypdf 7.2.0"]
    out = capsys.readouterr().out
    assert "Added 1 packages: pypdf 7.2.0" in out
    assert "pillow 11.3.0 -> 13.0.0" in out
    colab._report(before, {**before, "pypdf": "7.2.0"})
    assert "Unchanged: the 2 packages" in capsys.readouterr().out


def test_a_changed_package_that_is_loaded_asks_for_a_restart(capsys):
    colab._warn_if_in_use(["numpy 1.26.4 -> 2.5.5", "not-loaded 1.0 -> 2.0"])
    out = capsys.readouterr().out
    assert "Restart needed: pip replaced numpy," in out
    assert "not-loaded" not in out


def test_install_packages_records_what_it_did(capsys, monkeypatch):
    before = {"numpy": "1.26.4"}
    after = {"numpy": "1.26.4", "pypdf": "7.1.1", "pe-rag": "1.0.0"}
    states = iter([before, after])
    monkeypatch.setattr(colab, "installed", lambda: next(states))
    monkeypatch.setattr(colab, "_pip", lambda *args, **kwargs: True)
    assert sorted(colab.install_packages()) == ["pe-rag 1.0.0", "pypdf 7.1.1"]
    assert colab.LAST_INSTALL == "2 packages added; no preinstalled package changed"
    assert "Restart needed" not in capsys.readouterr().out
