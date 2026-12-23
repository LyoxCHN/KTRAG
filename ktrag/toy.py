"""Tiny illustrative fixtures: unit/smoke tests only; NEVER report as research data."""
from __future__ import annotations
import csv
from pathlib import Path
import random
from .io_utils import write_json

def generate_toy(output, n_train=42, n_test=18, seed=19):
    if n_train < 12 or n_test < 4:
        raise ValueError("Need at least 12 train and four test students")
    out = Path(output)
    out.mkdir(parents=True,exist_ok=True)
    (out/".toy_fixture").write_text("NOT_REAL_DATA",encoding="utf-8")
    rng = random.Random(seed)
    specs = [
        ("加法基础", "两位数加法", "12+23 等于多少？", "个位与个位相加，十位与十位相加。"),
        ("加法基础", "进位加法", "28+35 等于多少？", "个位相加后满十需要进位。"),
        ("减法基础", "两位数减法", "56-24 等于多少？", "先减个位，再减十位。"),
        ("减法基础", "退位减法", "52-28 等于多少？", "个位不够减时向十位借一。"),
        ("分数概念", "分数比较", "1/3 与 1/2 哪个大？", "单位分数的分母越小，值越大。"),
        ("分数概念", "同分母加法", "1/5+2/5 等于多少？", "同分母分数加法，分母不变，分子相加。"),
        ("图形周长", "周长概念", "正方形周长怎样计算？", "周长是四条边的总长度。"),
        ("图形周长", "长方形周长", "长方形长 4 宽 2，周长是多少？", "周长是两倍的长宽之和。"),
        ("数的运算", "乘法意义", "3 组每组 4 个，一共多少个？", "相同加数的和可以用乘法表示。"),
        ("数的运算", "乘法运算", "6×7 等于多少？", "利用乘法口诀得出结果。"),
        ("数的运算", "除法意义", "12 个平均分 3 组，每组几个？", "把总数平均分成相同组数。"),
        ("数的运算", "除法运算", "24÷6 等于多少？", "求 6 乘多少得到 24。"),
    ]
    # Many candidate examples per skill with non-identical text.
    questions = {}
    for i in range(36):
        broad, leaf, question, analysis = specs[i % len(specs)]
        # Distinct wording for the identical concept, enough for a tiny retrieval corpus.
        questions[str(i+1)] = {
            "content": question + f"（练习变式 {i // len(specs)+1}）",
            "analysis": analysis + f" 参照同类例题的第{i // len(specs)+1}种讲法。",
            "kc_routes": [f"小学数学>{broad}>{leaf}"],
            "answer": "TEST-ONLY", "options": None, "type": 0,
        }
    write_json(out/"metadata/questions.json", questions)

    cols = ["uid","fold","questions","concepts","responses","timestamps","selectmasks"]
    def make_row(uid, is_test):
        n = rng.randint(9, 15)
        qids = [str(rng.randint(1,36)) for _ in range(n)]
        # Students have broad concept-specific response biases.
        strong = rng.randint(0, 2)
        responses = [int(rng.random() < (0.35 + 0.22 * (int(q)%3 == strong)
                                         + 0.04 * (j / max(n,1)))) for j, q in enumerate(qids)]
        # Deliberately use underscore-delimited MULTI-KC question-level cells.
        conceptcells = [str((int(q)-1)%12+1) + "_" + str((int(q)-1)%4+13)
                        for q in qids]
        return {"uid": f"{'te' if is_test else 'tr'}_{uid}",
                "fold": str(uid%5), "questions": ",".join(qids),
                "concepts": ",".join(conceptcells),
                "responses": ",".join(map(str, responses)),
                "timestamps": ",".join(str(1000000+j*1000) for j in range(n)),
                "selectmasks": ",".join("1" for _ in range(n))}
    for file, rows in ((out/"question_level/train_valid_sequences_quelevel.csv",
                        [make_row(i,False) for i in range(n_train)]),
                       (out/"question_level/test_quelevel.csv",
                        [make_row(i,True) for i in range(n_test)])):
        file.parent.mkdir(parents=True, exist_ok=True)
        with open(file, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    return {"train_students":n_train, "test_students":n_test, "toy_only":True}
