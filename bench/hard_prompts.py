"""60 multi-step prompts with one checkable number each, so the benchmark also contains work that a
small model may get wrong. Without them every workload prompt is easy and routing is not tested.

No expected answer is typed in by hand: each one is computed here by brute force, by running the
program in the prompt, or by running the SQL. Written before any model was run on them; don't edit
them after seeing results, and don't use them as router training data.

    python -m bench.hard_prompts        # print all prompts with their answers
"""
from __future__ import annotations

import contextlib
import io
import itertools
import math
import sqlite3
from fractions import Fraction
from typing import Callable

SUFFIX = "\n\nFinish with a line of the form \"Answer: <number>\"."
FRACTION = " Give a fraction in lowest terms."


def _primes(a: int, b: int) -> list[int]:
    return [n for n in range(max(2, a), b + 1) if all(n % d for d in range(2, int(n ** 0.5) + 1))]


def _prob(space, event) -> Fraction:
    space = list(space)
    return Fraction(sum(1 for s in space if event(s)), len(space))


def _subset_sums(sizes: tuple[int, ...], limit: int) -> set[int]:
    reach = {0}
    for n in range(1, limit + 1):
        if any(n - s in reach for s in sizes):
            reach.add(n)
    return reach


# ------------------------------------------------------------------ numbers
def _same_gcd_lcm() -> int:
    return sum(1 for a in range(1, 721) for b in range(a, 721) if math.gcd(a, b) == 12 and math.lcm(a, b) == 720)


def _base(n: int, b: int) -> int:
    digits = ""
    while n:
        n, r = divmod(n, b)
        digits = str(r) + digits
    return int(digits)


NUMBERS: list[tuple[str, Callable]] = [
    ("Find the smallest positive integer that leaves remainder 2 when divided by 5, remainder 3 when divided by 7 "
     "and remainder 4 when divided by 9.",
     lambda: next(n for n in itertools.count(1) if (n % 5, n % 7, n % 9) == (2, 3, 4))),
    ("How many integers from 1 to 1000 inclusive are divisible by 3 or by 5, but not by both?",
     lambda: sum(1 for n in range(1, 1001) if (n % 3 == 0) != (n % 5 == 0))),
    ("What is the remainder when 7^222 is divided by 13?", lambda: pow(7, 222, 13)),
    ("How many zeros does 250! end with in base 10?",
     lambda: len(s := str(math.factorial(250))) - len(s.rstrip("0"))),
    ("How many positive divisors does 75600 have?", lambda: sum(1 for d in range(1, 75601) if 75600 % d == 0)),
    ("Add up all the prime numbers between 50 and 100. What is the total?", lambda: sum(_primes(50, 100))),
    ("What number is formed by the last two digits of 3^2027?", lambda: pow(3, 2027, 100)),
    ("Some three-digit numbers are equal to 19 times the sum of their own digits. Which is the largest one?",
     lambda: max(n for n in range(100, 1000) if n == 19 * sum(map(int, str(n))))),
    ("Write the decimal number 2026 in base 7.", lambda: _base(2026, 7)),
    ("How many integers from 1 to 500 inclusive are a perfect square or a perfect cube? Count a number that is "
     "both only once.", lambda: len({n ** 2 for n in range(1, 23)} | {n ** 3 for n in range(1, 8)})),
    ("What is the smallest positive integer n such that n! is divisible by one million?",
     lambda: next(n for n in itertools.count(1) if math.factorial(n) % 10 ** 6 == 0)),
    ("Two positive integers have greatest common divisor 12 and least common multiple 720. How many different "
     "unordered pairs fit?", _same_gcd_lcm),
]

# ------------------------------------------------------- counting, probability
_dice = list(itertools.product(range(1, 7), repeat=2))
_balls = list(itertools.combinations("RRRRRBBBBGGG", 3))


def _pairings(people: tuple[int, ...]) -> int:
    return 1 if not people else sum(_pairings(tuple(p for p in people[1:] if p != q)) for q in people[1:])


def _grid(w: int, h: int, blocked: tuple[int, int]) -> int:
    ways = {(0, 0): 1}
    for x, y in itertools.product(range(w + 1), range(h + 1)):
        if (x, y) != (0, 0):
            ways[x, y] = 0 if (x, y) == blocked else ways.get((x - 1, y), 0) + ways.get((x, y - 1), 0)
    return ways[w, h]


COUNTING: list[tuple[str, Callable]] = [
    ("How many distinct arrangements of the letters of BANANAS have no two A's next to each other?",
     lambda: sum(1 for p in set(itertools.permutations("BANANAS")) if "AA" not in "".join(p))),
    ("In how many ways can 8 people be split into 4 unordered pairs?", lambda: _pairings(tuple(range(8)))),
    ("Five cards numbered 1 to 5 are shuffled and laid in a row. What is the probability that no card lies in the "
     "position that matches its number?" + FRACTION,
     lambda: _prob(itertools.permutations(range(5)), lambda p: all(i != c for i, c in enumerate(p)))),
    ("A fair coin is flipped 8 times. What is the probability that two heads never come up in a row?" + FRACTION,
     lambda: _prob(itertools.product("HT", repeat=8), lambda s: "HH" not in "".join(s))),
    ("A bag holds 5 red, 4 blue and 3 green balls. Three are drawn without replacement. What is the probability "
     "that all three have different colours?" + FRACTION, lambda: _prob(_balls, lambda b: len(set(b)) == 3)),
    ("Two fair dice are rolled and at least one of them shows a 5. Given that, what is the probability that the sum "
     "is 9 or more?" + FRACTION, lambda: _prob([d for d in _dice if 5 in d], lambda d: sum(d) >= 9)),
    ("How many four-digit numbers have digits that strictly increase from left to right?",
     lambda: sum(1 for n in range(1000, 10000) if list(str(n)) == sorted(set(str(n))))),
    ("In how many ways can you make 50 cents from pennies (1), nickels (5), dimes (10) and quarters (25)?",
     lambda: sum(1 for q in range(3) for d in range(6) for n in range(11) if 25 * q + 10 * d + 5 * n <= 50)),
    ("2% of people have a condition. A test detects it in 95% of those who have it and is wrongly positive for 4% of "
     "those who don't. Someone tests positive. What is the probability that they have the condition?" + FRACTION,
     lambda: Fraction(2 * 95, 2 * 95 + 98 * 4)),
    ("How many subsets of {1, 2, ..., 10} contain no two consecutive integers? Count the empty set.",
     lambda: sum(1 for m in range(1024) if not m & (m >> 1))),
    ("You walk on a grid from (0, 0) to (6, 5), each step going one unit right or one unit up. How many routes never "
     "pass through the point (3, 2)?", lambda: _grid(6, 5, (3, 2))),
    ("A committee of 5 is picked from 6 engineers and 5 designers. How many committees have at least 2 people from "
     "each group?",
     lambda: sum(1 for c in itertools.combinations("EEEEEEDDDDD", 5) if min(c.count("E"), c.count("D")) >= 2)),
]


# ------------------------------------------------------------- word problems
def _tank() -> Fraction:
    a, b, drain = Fraction(1, 6), Fraction(1, 4), Fraction(1, 12)
    return 2 + (1 - 2 * (a + b - drain)) / (b - drain)


def _withdrawals() -> Fraction:
    balance = Fraction(5000)
    for _ in range(3):
        balance = balance * Fraction(106, 100) - 1000
    return round(balance, 2)


def _parking(minutes: int) -> Fraction:
    days, rest = divmod(minutes, 24 * 60)
    hours = math.ceil(rest / 60)
    return days * 20 + min(Fraction(20), 4 + Fraction(5, 2) * (hours - 1) if hours else Fraction(0))


WORD_PROBLEMS: list[tuple[str, Callable]] = [
    ("Pipe A fills a tank in 6 hours, pipe B fills it in 4 hours, and a drain empties a full tank in 12 hours. "
     "Starting from empty, all three are open. After 2 hours pipe A is shut; B and the drain stay open. How many hours "
     "after the start is the tank full?", _tank),
    ("Two stations are 310 km apart. A train leaves the first at 9:00 towards the second at 80 km/h. Another leaves "
     "the second at 9:30 towards the first at 100 km/h. How many minutes after 9:00 do they meet?",
     lambda: 30 + Fraction(310 - 40, 180) * 60),
    ("A jacket's price goes up 25%, then it is sold at 20% off, then 10% tax is added. The customer pays $132. What was "
     "the original price in dollars?", lambda: 132 / (Fraction(5, 4) * Fraction(4, 5) * Fraction(11, 10))),
    ("You have 40 litres of water with 15% salt. How many litres of water have to evaporate to make it 24% salt?",
     lambda: 40 - Fraction(6) / Fraction(24, 100)),
    ("Maya is three times as old as her son. In 12 years she will be twice as old as he is then. What is the sum of "
     "their ages today?", lambda: next(4 * s for s in range(1, 100) if 3 * s + 12 == 2 * (s + 12))),
    ("An account starts with $5,000 and earns 6% at the end of every year. Right after the interest is added, $1,000 is "
     "withdrawn. What is the balance after the third withdrawal, to the nearest cent?", _withdrawals),
    ("12 workers would finish a job in 15 days. After 5 days, 4 of them leave. How many days does the whole job take "
     "from start to finish?", lambda: 5 + Fraction(12 * 15 - 12 * 5, 8)),
    ("What is the smaller angle, in degrees, between the hour hand and the minute hand of a clock at 4:50?",
     lambda: min(d := abs(Fraction(60 * 4 + 50, 2) - 6 * 50), 360 - d)),
    ("A garage charges $4 for the first hour and $2.50 for each further hour or part of an hour, up to $20 for each "
     "24-hour period counted from arrival. A car arrives Monday 8:15 and leaves Wednesday 11:00. What does it cost in "
     "dollars?", lambda: _parking(2 * 24 * 60 + 165)),
    ("A driver covers 60 km at 40 km/h, the next 60 km at 60 km/h and the last 60 km at 120 km/h. What is the average "
     "speed for the whole trip in km/h?", lambda: 180 / (Fraction(60, 40) + 1 + Fraction(60, 120))),
    ("Pens come in packs of 6 and packs of 10, and packs can't be split. How many different totals from 1 to 60 pens "
     "can you buy exactly?", lambda: len(_subset_sums((6, 10), 60)) - 1),
    ("Dumplings are sold in boxes of 7, 10 and 12. What is the largest number of dumplings you can't buy exactly?",
     lambda: max(set(range(200)) - _subset_sums((7, 10, 12), 200))),
]

# -------------------------------------------------------------- code tracing
PROGRAMS = [
    """def add(x, bucket=[]):
    bucket.append(x)
    return sum(bucket)

print(add(3) + add(4) + add(5, []) + add(6))""",
    """fs = [lambda x: x * i for i in range(5)]
print(sum(f(2) for f in fs))""",
    """g = (n * n for n in range(1, 7))
a = sum(x for x in g if x % 2)
b = sum(g)
print(a * 10 + b)""",
    """total = 0
for n in range(2, 30):
    for d in range(2, n):
        if n % d == 0:
            break
    else:
        total += n
print(total)""",
    """calls = 0

def f(n):
    global calls
    calls += 1
    return n if n < 2 else f(n - 1) + f(n - 2)

f(9)
print(calls)""",
    """x = 0b101101
y = 0
while x:
    y = (y << 1) | (x & 1)
    x >>= 2
print(y ^ 0b11)""",
    """grid = [[0] * 3] * 3
for i in range(3):
    grid[i][i] += i + 1
print(sum(map(sum, grid)))""",
    """s = "9472618350"
print(int(s[1:8:2]) - int(s[::-3]))""",
    """n, steps = 27, 0
while n != 1 and steps < 20:
    n = n // 2 if n % 2 == 0 else 3 * n + 1
    steps += 1
print(n)""",
    """class A:
    n = 1

    def bump(self):
        self.n += 1
        return self.n

a, b = A(), A()
a.bump(); a.bump()
A.n = 10
print(a.n + b.n + b.bump() + A.n)""",
    """d = {1: 2, True: 5, 1.0: 7, "1": 11}
d[0] = d.pop(1) + len(d)
d[False] += 3
print(sum(d.values()))""",
    """rows = [(3, 1), (1, 2), (3, 0), (2, 2), (1, 0)]
rows.sort(key=lambda r: r[1])
rows.sort(key=lambda r: -r[0])
print(int("".join(str(a) + str(b) for a, b in rows)) % 1000)""",
]


def _run(src: str) -> Fraction:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(src, {})  # noqa: S102 - the programs above, nothing external
    return Fraction(out.getvalue().strip())


CODE = [(f"What does this Python 3 program print?\n\n```python\n{src}\n```", lambda src=src: _run(src))
        for src in PROGRAMS]

# -------------------------------------------------------- algorithms, logic, SQL
EDGES = {"AB": 7, "AC": 3, "BC": 2, "BD": 4, "CD": 8, "CE": 10, "DE": 3, "DF": 9, "EF": 5}
ITEMS = [(4, 10), (3, 7), (6, 13), (5, 11), (7, 16)]  # weight, value
MEETINGS = [(9, 11), (10, 12), (11, 13), (9, 10), (12, 14), (13, 15), (14, 17), (10, 11), (15, 16)]
TASKS = {"A": (3, ""), "B": (5, "A"), "C": (2, "A"), "D": (4, "BC"), "E": (6, "C"), "F": (3, "DE")}
_edges_text = ", ".join(f"{e[0]}-{e[1]} {w}" for e, w in EDGES.items())


def _shortest(a: str, b: str) -> int:
    dist = {n: math.inf for n in "ABCDEF"} | {a: 0}
    for _ in dist:
        for (u, v), w in EDGES.items():
            dist[v], dist[u] = min(dist[v], dist[u] + w), min(dist[u], dist[v] + w)
    return dist[b]


def _spanning_tree() -> int:
    best = math.inf
    for tree in itertools.combinations(EDGES, 5):
        seen = {"A"}
        for _ in range(5):
            seen |= {n for e in tree if seen & set(e) for n in e}
        if len(seen) == 6:
            best = min(best, sum(EDGES[e] for e in tree))
    return best


def _finish(task: str) -> int:
    days, needs = TASKS[task]
    return days + max((_finish(n) for n in needs), default=0)


def _lcs(a: str, b: str) -> int:
    subs = {c for n in range(len(a) + 1) for c in itertools.combinations(a, n)}

    def within(c) -> bool:
        it = iter(b)
        return all(ch in it for ch in c)
    return max(len(c) for c in subs if within(c))


def _edit(a: str, b: str) -> int:
    if not a or not b:
        return len(a) + len(b)
    return min(_edit(a[1:], b) + 1, _edit(a, b[1:]) + 1, _edit(a[1:], b[1:]) + (a[0] != b[0]))


def _max_meetings() -> int:
    def ok(ms) -> bool:
        ms = sorted(ms)
        return all(x[1] <= y[0] for x, y in zip(ms, ms[1:]))
    return max(n for n in range(len(MEETINGS) + 1) if any(ok(c) for c in itertools.combinations(MEETINGS, n)))


def _truthful() -> int:
    worlds = [w for w in itertools.product([True, False], repeat=6)
              if all(w[i] == (w.count(False) == i + 1) for i in range(6))]
    (world,) = worlds  # the puzzle must have exactly one solution
    return world.count(True)


def _matrix_chain(dims: tuple[int, ...]) -> int:
    if len(dims) == 2:
        return 0
    return min(_matrix_chain(dims[:k + 1]) + _matrix_chain(dims[k:]) + dims[0] * dims[k] * dims[-1]
               for k in range(1, len(dims) - 1))


def _probes(target: int) -> int:
    lo, hi, n = 0, 999, 0
    while lo <= hi:
        mid, n = (lo + hi) // 2, n + 1
        if mid == target:
            return n
        lo, hi = (mid + 1, hi) if mid < target else (lo, mid - 1)
    raise AssertionError("not found")


def _sql(query: str) -> int:
    db = sqlite3.connect(":memory:")
    db.executescript("""CREATE TABLE users(id, city); CREATE TABLE orders(user_id, amount);
        INSERT INTO users VALUES (1,'Pune'),(2,'Delhi'),(3,NULL),(4,'Pune'),(5,'Goa');
        INSERT INTO orders VALUES (1,50),(1,70),(2,NULL),(4,20),(4,20),(9,90),(NULL,10);""")
    (value,), = db.execute(query).fetchall()
    return value


_tables = ("Table users(id, city) has the rows (1,'Pune'), (2,'Delhi'), (3,NULL), (4,'Pune'), (5,'Goa'). Table "
           "orders(user_id, amount) has the rows (1,50), (1,70), (2,NULL), (4,20), (4,20), (9,90), (NULL,10). "
           "What single number does this query return?\n\n```sql\n{q}\n```")
_Q1 = ("SELECT COUNT(*) FROM users u LEFT JOIN orders o ON o.user_id = u.id\n"
       "WHERE u.city <> 'Delhi' AND (o.amount > 20 OR o.amount IS NULL);")
_Q2 = ("SELECT SUM(t.c * t.total) FROM (\n  SELECT COUNT(amount) AS c, COALESCE(SUM(DISTINCT amount), 5) AS total\n"
       "  FROM orders WHERE user_id IN (SELECT id FROM users) GROUP BY user_id\n) t;")

ALGORITHMS: list[tuple[str, Callable]] = [
    ("A backpack holds at most 15 kg. The items, as weight and value, are: "
     + ", ".join(f"{w} kg worth {v}" for w, v in ITEMS) + ". Each can be taken once. What is the highest total value?",
     lambda: max(sum(v for _, v in c) for n in range(6) for c in itertools.combinations(ITEMS, n)
                 if sum(w for w, _ in c) <= 15)),
    (f"An undirected graph has these weighted edges: {_edges_text}. What is the length of the shortest path from A "
     "to F?", lambda: _shortest("A", "F")),
    (f"These are the possible cables between six offices and their costs: {_edges_text}. What is the lowest total cost "
     "that still connects every office, directly or through others?", _spanning_tree),
    ("How long is the longest common subsequence of the strings \"ACGTTGCA\" and \"GATCTGAC\"? The characters need not "
     "be adjacent.", lambda: _lcs("ACGTTGCA", "GATCTGAC")),
    ("What is the Levenshtein distance between \"monday\" and \"nomads\"? Inserting, deleting and substituting one "
     "character each cost 1.", lambda: _edit("monday", "nomads")),
    ("One room, these requested meetings (start-end hour): " + ", ".join(f"{a}-{b}" for a, b in MEETINGS)
     + ". A meeting may start when another ends. What is the largest number of meetings that fit?", _max_meetings),
    ("A project has tasks A (3 days), B (5 days, after A), C (2 days, after A), D (4 days, after B and C), E (6 days, "
     "after C) and F (3 days, after D and E). With unlimited staff, how many days does it take?", lambda: _finish("F")),
    ("Six people each either always lie or always tell the truth. Person 1 says \"exactly 1 of us is a liar\", person 2 "
     "says \"exactly 2 of us are liars\", and so on up to person 6, who says \"exactly 6 of us are liars\". How many "
     "of them tell the truth?", _truthful),
    ("Matrices A (10x30), B (30x5), C (5x60) and D (60x8) are multiplied as ABCD. What is the smallest possible number "
     "of scalar multiplications, choosing the best order?", lambda: _matrix_chain((10, 30, 5, 60, 8))),
    ("A binary search runs on a sorted array holding 0, 1, ..., 999 with lo=0, hi=999 and mid=(lo+hi)//2. It "
     "stops when the middle element is the target. How many middle elements does it check to find 700?",
     lambda: _probes(700)),
    (_tables.format(q=_Q1), lambda: _sql(_Q1)),
    (_tables.format(q=_Q2), lambda: _sql(_Q2)),
]

TOPICS = {"numbers": NUMBERS, "counting": COUNTING, "word": WORD_PROBLEMS, "code": CODE, "algorithms": ALGORITHMS}


def _show(x) -> str:
    """Fraction(11, 30) -> '11/30', Fraction(277148, 100) -> '2771.48', 12 -> '12'."""
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    return f"{float(x):.2f}" if 100 % x.denominator == 0 else f"{x.numerator}/{x.denominator}"


def hard_groups() -> list[dict]:
    """One group per prompt, in the workload's format."""
    return [{"group": f"hard:{topic}:{i}", "kind": "hard", "prompt": text + SUFFIX, "expected": [_show(answer())],
             "negative_of": None}
            for topic, items in TOPICS.items() for i, (text, answer) in enumerate(items, 1)]


if __name__ == "__main__":
    for g in hard_groups():
        print(f"[{g['group']}] {g['prompt'].removesuffix(SUFFIX)}\n  => {g['expected'][0]}\n")
