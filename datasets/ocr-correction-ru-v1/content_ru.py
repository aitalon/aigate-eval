"""Fictional records only. No import from any evaluation corpus or customer material."""

from datetime import date, timedelta
from pathlib import Path
import hashlib, json, random, re, string
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
PLAN = dict(
    personal=1000,
    banking=1000,
    medical=1000,
    hr=1000,
    legal=1500,
    government=1000,
    accounting=1000,
    tables=1000,
    business=500,
    negative=1000,
)
SEED = 261228
TYPES = dict(
    person="PERSON",
    short="PERSON",
    gen="PERSON",
    dat="PERSON",
    name="PERSON",
    surname="PERSON",
    patronymic="PERSON",
    foreign="PERSON",
    phone="PHONE",
    email="EMAIL",
    address="ADDRESS",
    abroad="ADDRESS",
    birth="DATE_OF_BIRTH",
    passport="PASSPORT.RU",
    series="PASSPORT.RU",
    number="PASSPORT.RU",
    snils="SNILS",
    inn="INN",
    orginn="INN",
    license="DRIVER_LICENSE",
    vin="VIN",
    plate="VEHICLE_REGISTRATION",
    oms="OMS",
    dms="DMS",
    account="BANK_ACCOUNT",
    corr="BANK_ACCOUNT",
    card="BANK_CARD",
    bik="BIK",
    ogrn="OGRN",
    kpp="KPP",
)
# Forms are inflected as a single record. Russian names and surnames can coincide by chance.
NAMES = [
    ("Иван Ивана Ивану", "Андреевич", "Михаилов Петров Лыков Галеев Терёшин Хлебников"),
    ("Пётр Петра Петру", "Ильич", "Князев Ильин Иванов Воронцов Орехов-Вязов"),
    ("Тимур Тимура Тимуру", "Рустамович", "Фазылов Ганиев Нуриев Закиров Абдуллин"),
    ("Арсен Арсена Арсену", "Давидович", "Арамов Григорян Саркисов Акопян"),
    ("Семён Семёна Семёну", "Львович", "Ковалёв Леснов-Речкин Смирнов Рябов"),
    ("Батыр Батыра Батыру", "Амирович", "Тулегенов Ахметов Жумаев Исаков"),
    ("Юрий Юрия Юрию", "Павлович", "Белов Кошелев Чижов Носов-Звонов"),
    ("Ринат Рината Ринату", "Игоревич", "Сафин Долгов Лапин Сагитов"),
    ("Анна Анны Анне", "Сергеевна", "Зимина Иванова Орлова-Лугова Лебедева"),
    ("Мария Марии Марии", "Олеговна", "Соловьёва Денисова-Рогова Попова Громова"),
    ("Зарина Зарины Зарине", "Тимуровна", "Каримова Усманова Назарова Магомедова"),
    ("Елена Елены Елене", "Аркадьевна", "Чернова Вьюгина Степанова Волкова"),
    ("Гульнара Гульнары Гульнаре", "Рашидовна", "Хасанова Юсупова Шарипова Булатова"),
    ("Алёна Алёны Алёне", "Михайловна", "Журавлёва Морозова Ежова-Миронова Рощина"),
    ("Ольга Ольги Ольге", "Ильинична", "Ясенева Смирнова Лунёва Шишкина"),
    ("София Софии Софии", "Антоновна", "Данилова Лисова Шелестова Мальцева"),
]
CITIES = [
    ("Якутск", "Республика Саха"),
    ("Пермь", "Пермский край"),
    ("Омск", "Омская область"),
    ("Казань", "Татарстан"),
    ("Уфа", "Башкортостан"),
    ("Самара", "Самарская область"),
    ("Тула", "Тульская область"),
    ("Сочи", "Краснодарский край"),
    ("Ижевск", "Удмуртия"),
    ("Томск", "Томская область"),
    ("Владивосток", "Приморский край"),
    ("Улан-Удэ", "Бурятия"),
    ("Мурманск", "Мурманская область"),
    ("Чита", "Забайкальский край"),
    ("Грозный", "Чечня"),
    ("Санкт-Петербург", "Санкт-Петербург"),
    ("Москва", "Москва"),
    ("Псков", "Псковская область"),
    ("Кызыл", "Тыва"),
    ("Нальчик", "Кабардино-Балкария"),
    ("Рязань", "Рязанская область"),
    ("Архангельск", "Архангельская область"),
    ("Киров", "Кировская область"),
]
ITEMS = [
    ("Модуль ввода", "MV-90"),
    ("Муфта привода", "МФ-04"),
    ("Датчик давления", "DP-2B"),
    ("Клапан обратный", "КЛ-51"),
    ("Насос дозатора", "НС-17"),
    ("Плата реле", "R8-D"),
    ("Термопара", "ТП-13"),
    ("Кабель питания", "CBL-3"),
    ("Фильтр сетчатый", "F-6S"),
    ("Опора вала", "ОВ-109"),
    ("Разъём угловой", "RJ-40"),
    ("Лоток монтажный", "ЛТ-3"),
]
TESTS = [
    ("Гемоглобин", 110, 168),
    ("Глюкоза", 3, 8),
    ("СОЭ", 2, 16),
    ("Тромбоциты", 160, 350),
    ("Лейкоциты", 4, 10),
    ("Креатинин", 52, 121),
    ("Ферритин", 13, 115),
]


def stable(*args):
    return int.from_bytes(hashlib.sha256(str((SEED, *args)).encode()).digest()[:8], "big")


@lru_cache(maxsize=16)
def templates(cat):
    data = json.loads((ROOT / "generators" / cat / "templates.json").read_text(encoding="utf-8-sig"))
    assert len(data) >= 20 and len({x["slug"] for x in data}) == len(data)
    return data


def records(n, idx=1):
    r = random.Random(stable(n, idx))
    choose, ri = r.choice, r.randint

    def digits(k):
        return str(r.randrange(10**k)).zfill(k)

    def dt(day):
        return day.strftime("%d.%m.%Y")

    def money(cents):
        return f"{cents // 100:,}".replace(",", " ") + f",{cents % 100:02d}"

    names, pat, family = choose(NAMES)
    last = choose(family.split())
    first, g, d = names.split()

    def inflect(end):
        return "-".join(s[:-1] + "ой" if pat.endswith("а") else s + end for s in last.split("-"))

    person = f"{last} {first} {pat}"
    suffix = "ой" if pat.endswith("а") else ""
    short = f"{last} {first[0]}.{pat[0]}."
    gen = f"{inflect('а')} {g} " + (pat[:-1] + suffix if suffix else pat + "а")
    dat = f"{inflect('у')} {d} " + (pat[:-1] + suffix if suffix else pat + "у")
    city, region = choose(CITIES)
    stamp = date(2022, 1, 1) + timedelta(days=ri(0, 1800))
    months = choose([3, 6, 9, 12, 18, 24, 36, 48])
    series = "00 " + digits(2)
    number = "0" + digits(5)
    sn = digits(9)
    card = "0000" + digits(12)
    price, qty = ri(1100, 920000), ri(1, 60)
    total = price * qty
    product, model = choose(ITEMS)
    test, lo, hi = choose(TESTS)
    seq = f"{n:05d}" + ("" if idx == 1 else f"-{idx}")
    mark = choose(["О0", "I1", "З3", "Ч4", "5S", "б6", "В8", "9g", "B0", "q9", "l1", "6Б"])
    prefix = choose(["ЛК", "ТМ", "РУ", "AБ", "ОП", "МВ", "ПД", "ЭС", "ДС", "НК", "ИТ"])
    street = choose(
        ["Макетная", "Тестовая Аллея", "Семи Версий", "Учебный Луч", "Чертёжная Дуга", "Нулевого Цикла"]
    )
    company = choose(
        [
            "Вектор",
            "Рубеж",
            "Лён",
            "Мезон",
            "Омега",
            "Восход",
            "Пиксель",
            "Полюс",
            "Семь",
            "Точка",
            "Буква",
        ]
    )
    company += "-" + choose(["Макет", "Эскиз", "Образец", "Учпроект", "Демо", "Эксперимент"])
    car = "АВЕКМНОРСТУХ"
    rec = dict(
        ref=f"{prefix}-{seq}/{stamp.year % 100}",
        code=f"{mark}-{seq}-{digits(2)}",
        date=dt(stamp),
        start=dt(stamp - timedelta(days=ri(0, 24))),
        end=dt(stamp + timedelta(days=30 * months)),
        year=str(stamp.year),
        birth=dt(date(1954, 1, 1) + timedelta(days=ri(0, 14800))),
        time=f"{ri(7, 21):02d}:{ri(0, 59):02d}",
        person=person,
        short=short,
        surname=last,
        name=first,
        patronymic=pat,
        gen=gen,
        dat=dat,
        foreign=choose(
            [
                "Zoë Hart",
                "Мэй Ли",
                "Noah Weiss",
                "Али Хан",
                "Анна-Мария Вайс",
                "René Huet",
                "Джон О’Нил",
                "Энх Болд",
            ]
        ),
        city=city,
        region=region,
        address=f"г. {city}, ул. {street}, д. {ri(1, 170)}, кв. {ri(1, 88)}",
        abroad=choose(
            [
                "12 Demo St, Leeds",
                "Rue Fictive 27, Lyon",
                "Алматы, пер. Макета, 4",
                "Testweg 9, Bonn",
                "Ереван, ул. Эскиза, 5",
            ]
        ),
        phone=choose(["+7 (000) ", "8 000 ", "+7-000-"]) + digits(3) + "-" + digits(2) + "-" + digits(2),
        email=f"{choose(['mail', 'test', 'staff', 'info', 'user'])}.{n:05d}.{idx}@example.invalid",
        passport=series + " " + number,
        series=series,
        number=number,
        issue=dt(stamp - timedelta(days=ri(150, 2560))),
        department="000-" + digits(3),
        snils=f"{sn[:3]}-{sn[3:6]}-{sn[6:]} 99",
        inn="0000" + digits(8),
        license="00 " + digits(2) + " " + digits(6),
        vin="000" + "".join(r.choices("ABCDEFGHJKLMNPR0123456789", k=10)) + digits(4),
        plate=choose(car) + digits(3) + choose(car) + choose(car) + " 00",
        oms="0000" + digits(12),
        dms="ДМС-00/" + digits(8),
        org=choose(["ООО", "АО", "НПО"]) + f" «{company}»",
        bank=f"Банк «{company}»",
        account="40702810" + "000" + digits(9),
        corr="30101810" + "000" + digits(9),
        card=" ".join(card[i : i + 4] for i in range(0, 16, 4)),
        bik="04000" + digits(4),
        ogrn="000" + digits(10),
        kpp="0000" + digits(5),
        orginn="0000" + digits(6),
        amount=money(ri(11000, 59000000)),
        qty=str(qty),
        price=money(price),
        total=money(total),
        vat=money(round(total / 6)),
        rate=f"{ri(4, 23)},{ri(0, 9)}",
        term=str(months),
        role=choose(
            [
                "инженер",
                "технолог",
                "архивист",
                "оператор",
                "мастер",
                "аналитик",
                "логист",
                "диспетчер",
                "бухгалтер",
                "лаборант",
            ]
        ),
        unit=choose(
            [
                "Отдел учёта",
                "Участок Б",
                "Склад № 4",
                "Филиал 03",
                "Бюро заявок",
                "Цех сборки",
                "Отдел сбыта",
                "Группа С",
            ]
        ),
        product=product,
        model=model,
        serial=f"{mark}{digits(3)}-{prefix}-{digits(5)}",
        sku=f"{model}/{mark}-{digits(3)}",
        secret=f"ДЕМО-{company.split('-')[0]}-{digits(4)}",
        diagnosis=choose(["близорукость", "ринит", "дерматит", "астигматизм", "анемия", "мигрень"]),
        test=test,
        value=str(ri(lo, hi)),
        drug=choose(["Учебин", "Макетол", "Тестоформ", "Демоцин"]),
        court=f"Учебный суд г. {city}",
        case=f"А00-{digits(5)}/{stamp.year}",
        area=f"{ri(22, 148)},{ri(0, 9)}",
        meter="СЧ-" + digits(8),
        reading=str(ri(1800, 59800)),
        note=choose(["без замечаний", "повторный осмотр", "на согласовании", "ожидает сверки"]),
    )

    def check(s, weights):
        return str(sum(int(d) * w for d, w in zip(s, weights, strict=True)) % 11 % 10)

    a = rec["inn"][:10]
    a += check(a, (7, 2, 4, 10, 3, 5, 9, 4, 6, 8))
    rec["inn"] = a + check(a, (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8))
    a = rec["orginn"][:9]
    rec["orginn"] = a + check(a, (2, 4, 10, 3, 5, 9, 4, 6, 8))
    rec["ogrn"] = rec["ogrn"][:12] + str(int(rec["ogrn"][:12]) % 11 % 10)
    sn = "00" + sn[2:]
    cs = sum(int(d) * w for d, w in zip(sn, range(9, 0, -1))) % 101 % 100
    rec["snils"] = f"{sn[:3]}-{sn[3:6]}-{sn[6:]} {cs:02d}"

    def luhn(s):
        return s + str(-sum(sum(map(int, str(int(d) * (2 - i % 2)))) for i, d in enumerate(s)) % 10)

    pan = luhn(card[:15])
    rec["card"] = " ".join(pan[i : i + 4] for i in range(0, 16, 4))
    policy = rec["oms"][:15]
    oddeven = policy[::-1]
    cs = -sum(map(int, oddeven[1::2] + str(2 * int(oddeven[::2])))) % 10
    rec["oms"] = policy + str(cs)
    for name, prefix in [("account", rec["bik"][-3:]), ("corr", "0" + rec["bik"][4:6])]:
        s = rec[name]
        cs = sum(int(d) * [7, 1, 3][i % 3] for i, d in enumerate(prefix + s))
        rec[name] = s[:8] + str((-7 * cs) % 10) + s[9:]
    vin = rec["vin"]
    vmap = {
        ch: i + 1
        for i, group in enumerate(("AJ", "BKS", "CLT", "DMU", "ENV", "FW", "GPX", "HY", "RZ"))
        for ch in group
    }
    # Restricted VIN alphabet; the check position uses X for residue 10.
    residue = (
        sum(
            (int(ch) if ch.isdigit() else vmap[ch]) * w
            for ch, w in zip(vin, (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2))
        )
        % 11
    )
    rec["vin"] = vin[:8] + ("X" if residue == 10 else str(residue)) + vin[9:]
    return rec


def make(n, cat, index):
    variants = templates(cat)
    t = variants[index % len(variants)]
    r = random.Random(stable(n, "text"))
    fields = {}

    def line(s):
        heading = s.startswith("# ")
        s = re.sub(r"\[([^\[\]]*~[^\[\]]*)\]", lambda m: r.choice(m[1].split("~")), s.removeprefix("# "))
        cells = []
        for part in s.split("|"):
            text, entities = "", []
            for literal, key, _, _ in string.Formatter().parse(part.strip()):
                text += literal
                if key is None:
                    continue
                k = key.rstrip("0123456789")
                ix = int(key[len(k) :] or 1)
                if ix not in fields:
                    fields[ix] = records(n, ix)
                val = fields[ix][k]
                if cat != "negative" and (k in TYPES or k == "secret"):
                    typ = "PII." + TYPES[k] if k != "secret" else "CONFIDENTIAL.BUSINESS"
                    entities.append(
                        dict(start=len(text), end=len(text) + len(val), type=typ, text=val, field=key)
                    )
                text += val
            cells.append((text, entities))
        return heading, cells

    extra = []
    if cat == "negative" and (index // len(variants) + index % len(variants)) % 4 == 0:
        key = r.choice(["inn", "orginn", "card", "snils", "ogrn"])
        s = records(n)[key]
        s = s[:-1] + str((int(s[-1]) + 1) % 10)
        extra.append((False, [("Контрольный вектор " + s + "  /  сумма неверна", [])]))
    if index % 7 == 1:
        extra.append(
            (
                False,
                [
                    (
                        r.choice(
                            [
                                "Archive copy",
                                "Uchebnyy obrazets",
                                "Proverka dannykh",
                                "Copy for internal use",
                                "Testovaya zapis",
                            ]
                        )
                        + " / "
                        + records(n)["code"],
                        [],
                    )
                ],
            )
        )
    return dict(
        document_id=f"doc-{n:06}",
        template_id=cat + "-" + t["slug"],
        family_id=cat + "-" + t["family"],
        layout=t["layout"],
        category=cat,
        source="synthetic_render",
        seed=stable(n, "render"),
        body=[[line(t["title"])]]
        + [[line(s) for s in b] for b in t["blocks"]]
        + ([extra] if extra else []),
        invalid_checksum_control=(
            cat == "negative" and (index // len(variants) + index % len(variants)) % 4 == 0
        ),
    )


def plan():
    starts = {}
    base = 1
    for cat, size in PLAN.items():
        starts[cat] = base
        base += size
    for index in range(max(PLAN.values())):
        for cat, size in PLAN.items():
            if index < size:
                yield starts[cat] + index, cat, index
