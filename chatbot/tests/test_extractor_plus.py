import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from barter_bot import extractor_plus as X  # noqa: E402


def test_spoken_numbers():
    assert X.extract_quantity("عندي خمسه وتلاتين طن حديد")["value"] == 35
    assert X.extract_quantity("محتاج 13 ونص طن")["value"] == 13.5
    assert X.extract_quantity("ستين شيكاره اسمنت")["unit"] == "شيكارة"


def test_glued_digits_and_units():
    q = X.extract_quantity("بيع 5طن حديد")
    assert q["value"] == 5 and q["unit"] == "طن"


def test_city_exact_fuzzy_and_longest():
    assert X.extract_city("خردة في العاشر من رمضان") == "العاشر من رمضان"
    assert X.extract_city("المكان برج العرب الجديده") == "برج العرب الجديده"
    assert X.extract_city("بالمنصورة") == "المنصوره"


def test_no_city_when_absent():
    assert X.extract_city("عايز اعرف سعر الاسمنت") is None
