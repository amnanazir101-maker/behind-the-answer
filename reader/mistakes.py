"""The 15 questions, the mistakes that students make in them, a short help for every mistake (English and Urdu),
and a check question for every mistake.

A check question is made by a small program, not by a language model: the numbers are chosen so that the wrong idea leads to a
different answer than the right idea. So the next answer of the student shows whether the wrong idea is still there.
"""

import random
import re
from dataclasses import dataclass
from fractions import Fraction
from math import gcd


def plain(s: str) -> str:
    """Readable text for the LaTeX in the data: \\( \\frac{1}{3} \\) -> 1/3."""
    s = re.sub(r"(\d)\s*\\frac\{([^}]*)\}\{([^}]*)\}", r"\1 \2/\3", s)
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", s)
    s = s.replace(r"\times", "×").replace(r"\div", "÷").replace(r"\square", "□").replace(r"\(", "").replace(r"\)", "")
    return re.sub(r"\s+", " ", s).strip()


@dataclass(frozen=True)
class Question:
    id: int
    topic: str
    text: str
    right: str       # plain text of the right option
    good: str        # one line: what a correct reason says


@dataclass(frozen=True)
class Probe:
    text: str
    right: str
    wrong: tuple     # what the same wrong idea would give (may be empty)
    steps: str


@dataclass(frozen=True)
class Mistake:
    q: int
    code: str
    name: str        # for the list of the teacher
    thinks: str      # one line that a teacher could write before seeing any answer
    help: str
    name_ur: str
    help_ur: str


QUESTIONS = {x.id: x for x in [
    Question(31772, "Fraction of a shape", "A triangle is split into 9 equal smaller triangles. 6 of them are shaded. What fraction of the shape is NOT shaded? Give your answer in its simplest form.", "1/3", "3 of the 9 triangles are not shaded, so it is 3/9, and 3/9 simplifies to 1/3."),
    Question(31774, "Dividing a fraction", "Calculate 1/2 ÷ 6", "1/12", "Dividing by 6 is the same as multiplying by 1/6, so 1/2 × 1/6 = 1/12."),
    Question(31777, "Fraction of an amount", "A box contains 120 counters. The counters are red or blue. 3/5 of the counters are red. How many red counters are there?", "72", "120 divided by 5 is 24, and 24 times 3 is 72."),
    Question(31778, "Equivalent fractions", "A/10 = 9/15. What is the value of A?", "6", "Simplify 9/15 to 3/5, then multiply top and bottom by 2 to get 6/10."),
    Question(32829, "Simple equation", "2y = 24. What is the value of y?", "12", "2y means 2 times y, so divide 24 by 2 to get 12."),
    Question(32833, "Fraction times a whole number", "Calculate 2/3 × 5", "3 1/3", "Multiply only the top number: 2 times 5 is 10, so 10/3, which is 3 1/3."),
    Question(32835, "Comparing decimals", "Which number is the greatest? 6, 6.2, 6.079 or 6.0001", "6.2", "All have 6 ones, and 6.2 has the most tenths, so it is the greatest."),
    Question(33471, "Fraction of an amount, the rest", "A bag contains 24 yellow and green balls. 3/8 of the balls are yellow. How many of the balls are green?", "15", "3/8 are yellow so 5/8 are green; 24 divided by 8 is 3, and 3 times 5 is 15 (or 24 take away 9)."),
    Question(33472, "Adding fractions", "1/3 + 2/5 =", "11/15", "Make the bottom numbers the same: 5/15 + 6/15 = 11/15."),
    Question(33474, "Fraction of a fraction", "Sally has 2/3 of a whole cake in the fridge. Robert eats 1/3 of this piece. Which number sentence gives the fraction of the whole cake that Robert has eaten?", "1/3 × 2/3", "A third OF two thirds means multiply: 1/3 × 2/3."),
    Question(76870, "Angles of a polygon", "This is part of a regular polygon. One angle is 144°. How many sides does it have?", "10", "The outside angle is 180 − 144 = 36, and 360 divided by 36 is 10."),
    Question(89443, "Negative numbers", "What number belongs in the box? (−8) − (−5) = □", "-3", "Taking away −5 is the same as adding 5, so −8 + 5 = −3."),
    Question(91695, "Number patterns", "Dots are arranged in patterns: pattern 1 has 6 dots, pattern 2 has 10, pattern 3 has 14 and pattern 4 has 18. How many dots are in pattern 6?", "26", "It goes up by 4 every time, so pattern 5 is 22 and pattern 6 is 26."),
    Question(104665, "Inverse proportion", "It takes 3 people a total of 192 hours to build a wall. How long would it take if 12 people built the same wall?", "48 hours", "12 people is 4 times as many, so it takes 4 times less time: 192 divided by 4 is 48."),
    Question(109465, "Probability words", "The probability of an event is 0.9. Which word describes it best?", "Likely", "0.9 is close to 1, which is certain, but not quite 1, so it is likely."),
]}

MISTAKES = [
    Mistake(31772, "Incomplete", "Does not simplify", "3 of 9 are not shaded, so 3/9 (does not simplify the fraction).", "You found 3/9, and that is correct so far. Now divide the top and the bottom by the same number until you cannot any more.", "کسر کو سادہ نہیں کیا", "آپ کا 3/9 درست ہے۔ اب اوپر اور نیچے والے عدد کو ایک ہی عدد سے تقسیم کریں، یہاں تک کہ مزید تقسیم نہ ہو سکے۔"),
    Mistake(31772, "WNB", "Compares the two parts", "3 are not shaded and 6 are shaded, so 3/6 (compares the parts instead of the whole).", "The bottom number is ALL the parts, shaded and not shaded together. Count them all first.", "دو حصوں کا آپس میں مقابلہ", "نیچے والا عدد تمام حصوں کی تعداد ہے، رنگے ہوئے اور سادہ ملا کر۔ پہلے سب حصے گنیں۔"),
    Mistake(31774, "FlipChange", "Divides the bottom numbers", "2 divided by 6 is 3 and the 1 stays, so 3 or 1/3 (divides the bottom number).", "Think of half a roti shared by 6 people. Each piece is smaller than the half, so the bottom number has to grow.", "نیچے والے عدد کو تقسیم کیا", "آدھی روٹی کو 6 لوگوں میں بانٹنے کا سوچیں۔ ہر ٹکڑا آدھی روٹی سے چھوٹا ہوگا، اس لیے نیچے والا عدد بڑا ہونا چاہیے۔"),
    Mistake(31774, "Mult", "Multiplies instead of dividing", "Half of 6 is 3 (multiplies 1/2 by 6 instead of dividing).", "Half of 6 is 1/2 × 6. Here 1/2 is shared into 6 parts, so the answer must be smaller than 1/2.", "تقسیم کی جگہ ضرب", "6 کا آدھا تو 1/2 × 6 ہے۔ یہاں 1/2 کے 6 حصے کرنے ہیں، اس لیے جواب 1/2 سے چھوٹا ہونا چاہیے۔"),
    Mistake(31774, "SwapDividend", "Divides the wrong way round", "6 divided by 2 is 3 (swaps which number is divided).", "Read it from the left: start with 1/2, then share it into 6 parts. The order matters.", "الٹی ترتیب سے تقسیم", "بائیں طرف سے پڑھیں: پہلے 1/2 لیں، پھر اس کے 6 حصے کریں۔ تقسیم میں ترتیب اہم ہے۔"),
    Mistake(31777, "Incomplete", "Stops after one part", "120 divided by 5 is 24 (finds one fifth and stops).", "24 is ONE fifth. The question asks for three fifths, so you need three of them.", "ایک حصے پر رک گیا", "24 صرف ایک پانچواں حصہ ہے۔ سوال میں تین پانچویں حصے پوچھے گئے ہیں، اس لیے ایسے تین حصے لیں۔"),
    Mistake(31777, "Irrelevant", "Uses a fact that does not belong", "60 is in the 5 times table, so it is 60 (uses an unrelated number fact).", "Draw a bar for 120 and cut it into 5 equal parts. How much is one part? How much are three parts?", "غیر متعلق بات استعمال کی", "120 کے لیے ایک پٹی بنائیں اور اسے 5 برابر حصوں میں کاٹیں۔ ایک حصہ کتنا ہے؟ تین حصے کتنے ہیں؟"),
    Mistake(31777, "Wrong Fraction", "Finds the other part", "24 times 2 is 48 (finds the blue counters instead of the red ones).", "You found the rest. Read again which part the question asks for.", "دوسرا حصہ نکال لیا", "آپ نے باقی حصہ نکالا ہے۔ دوبارہ پڑھیں کہ سوال کس حصے کا پوچھ رہا ہے۔"),
    Mistake(31778, "Additive", "Adds or takes away instead of scaling", "15 take away 5 is 10, so 9 take away 5 is 4 (adds or subtracts).", "Equal fractions are made by multiplying or dividing the top and the bottom by the same number, not by adding.", "ضرب کی جگہ جمع یا تفریق", "برابر کسریں اوپر اور نیچے والے عدد کو ایک ہی عدد سے ضرب یا تقسیم کرنے سے بنتی ہیں، جمع یا تفریق سے نہیں۔"),
    Mistake(31778, "Irrelevant", "Uses a fact that does not belong", "9 and 15 are in the 3 times table, so it is 3 (uses an unrelated number fact).", "First make 9/15 as simple as you can. Then ask: what do I multiply to get 10 at the bottom?", "غیر متعلق بات استعمال کی", "پہلے 9/15 کو سادہ ترین شکل میں لکھیں۔ پھر سوچیں: نیچے 10 بنانے کے لیے کس سے ضرب دوں؟"),
    Mistake(31778, "WNB", "Keeps the top number", "The top number stays the same, so it is 9.", "If the bottom number changes, the top number has to change in the same way.", "اوپر والا عدد نہیں بدلا", "اگر نیچے والا عدد بدلے تو اوپر والا عدد بھی اسی طرح بدلنا چاہیے۔"),
    Mistake(32829, "Adding terms", "Reads 2y as 2 + y", "22 add 2 is 24 (reads 2y as 2 plus y).", "2y is short for 2 × y. Two lots of y make 24.", "2y کو 2 جمع y سمجھا", "2y کا مطلب 2 ضرب y ہے۔ دو y مل کر 24 بناتے ہیں۔"),
    Mistake(32829, "Inverse operation", "Multiplies instead of dividing", "24 times 2 is 48 (multiplies instead of dividing).", "Put your answer back: is 2 × 48 equal to 24? To undo ×2, divide by 2.", "تقسیم کی جگہ ضرب", "اپنا جواب واپس رکھ کر دیکھیں: کیا 2 × 48 برابر 24 ہے؟ 2 سے ضرب کو ختم کرنے کے لیے 2 سے تقسیم کریں۔"),
    Mistake(32829, "Not variable", "Reads the letter as a missing digit", "y is 4 because 2y becomes 24 (reads the letter as a digit).", "y is a number, not a missing digit. 2y means 2 times that number.", "حرف کو ہندسہ سمجھا", "y ایک پورا عدد ہے، چھپا ہوا ہندسہ نہیں۔ 2y کا مطلب ہے 2 ضرب وہ عدد۔"),
    Mistake(32833, "Duplication", "Multiplies top and bottom", "2 times 5 is 10 and 3 times 5 is 15, so 10/15 (multiplies both).", "10/15 is the same as 2/3, so nothing has changed. Five lots of 2 thirds are 10 thirds: only the top grows.", "اوپر نیچے دونوں کو ضرب دی", "10/15 تو 2/3 ہی ہے، یعنی کچھ بدلا ہی نہیں۔ 2 تہائی کے 5 گنا 10 تہائی ہیں: صرف اوپر والا عدد بڑھتا ہے۔"),
    Mistake(32833, "Inversion", "Flips as in dividing", "Keep, change, flip: 2/3 × 1/5 = 2/15 (flips, or multiplies only the bottom).", "Flipping is only for dividing. Five lots of 2/3 must be more than 2/3.", "تقسیم والا طریقہ لگا دیا", "الٹانا صرف تقسیم میں ہوتا ہے۔ 2/3 کے 5 گنا کو 2/3 سے بڑا ہونا چاہیے۔"),
    Mistake(32833, "Wrong Operation", "Adds instead of multiplying", "5 and 2/3 together is 5 2/3 (adds).", "× 5 means five lots of 2/3: 2/3 + 2/3 + 2/3 + 2/3 + 2/3.", "ضرب کی جگہ جمع", "5 سے ضرب کا مطلب ہے 2/3 کو پانچ بار جمع کرنا۔"),
    Mistake(32835, "Ignores zeroes", "Ignores the zeros after the point", "Take away the 0 and 6.079 becomes 6.79 (ignores the zeros).", "The zero keeps the place. 6.079 has 0 tenths, 6.2 has 2 tenths.", "نقطے کے بعد صفر کو نظر انداز کیا", "صفر جگہ بتاتا ہے۔ 6.079 میں 0 دسواں حصہ ہے، 6.2 میں 2 دسویں حصے ہیں۔"),
    Mistake(32835, "Longer is bigger", "Longer decimal is bigger", "It has the most digits, so it is the biggest.", "Compare from the left: ones, then tenths, then hundredths. The number of digits does not matter.", "لمبا عدد بڑا سمجھا", "بائیں سے موازنہ کریں: پہلے اکائیاں، پھر دسویں، پھر سوویں حصے۔ ہندسوں کی تعداد اہم نہیں۔"),
    Mistake(32835, "Shorter is bigger", "Shorter decimal is bigger", "The more digits after the point, the smaller the number, so the shortest is the greatest.", "Compare from the left: ones, then tenths. 6.2 is the same as 6.2000.", "چھوٹا لکھا عدد بڑا سمجھا", "بائیں سے موازنہ کریں: پہلے اکائیاں، پھر دسویں حصے۔ 6.2 اور 6.2000 ایک ہی ہیں۔"),
    Mistake(32835, "Whole numbers larger", "Whole numbers beat decimals", "6 is a whole number and the others are decimals, so 6 is the greatest.", "6 is the same as 6.0. A decimal adds something to the whole number.", "پورے عدد کو بڑا سمجھا", "6 اور 6.0 ایک ہی ہیں۔ اعشاریہ پورے عدد میں کچھ اضافہ کرتا ہے۔"),
    Mistake(33471, "Incomplete", "Stops after one part", "24 divided by 8 is 3 (finds one eighth and stops).", "3 is ONE eighth. How many eighths are green?", "ایک حصے پر رک گیا", "3 صرف ایک آٹھواں حصہ ہے۔ سبز کتنے آٹھویں حصے ہیں؟"),
    Mistake(33471, "Wrong fraction", "Finds the other part", "24 divided by 8 times 3 is 9 (finds the yellow balls instead of the green ones).", "You found the yellow balls. The question asks for the green ones.", "دوسرا حصہ نکال لیا", "آپ نے پیلی گیندیں نکالی ہیں۔ سوال سبز گیندوں کا ہے۔"),
    Mistake(33472, "Adding across", "Adds tops and bottoms", "1 add 2 is 3 and 3 add 5 is 8, so 3/8 (adds the tops and the bottoms).", "Thirds and fifths are pieces of different size. Cut them into pieces of the same size first: fifteenths.", "اوپر سے اوپر، نیچے سے نیچے جمع", "تہائی اور پانچویں حصے مختلف سائز کے ٹکڑے ہیں۔ پہلے انہیں ایک سائز کے ٹکڑوں میں بدلیں: پندرھویں حصے۔"),
    Mistake(33472, "Denominator-only change", "Changes only the bottoms", "The bottom becomes 15 and 1 add 2 is 3, so 3/15 (changes only the bottoms).", "When the bottom is multiplied, the top must be multiplied by the same number: 1/3 = 5/15.", "صرف نیچے والا عدد بدلا", "جب نیچے والے عدد کو ضرب دیں تو اوپر والے کو بھی اسی سے ضرب دیں: 1/3 = 5/15"),
    Mistake(33472, "Incorrect equivalent fraction addition", "Adds the bottoms at the end", "5/15 add 6/15 is 11/30 (adds the bottom numbers).", "5 fifteenths and 6 fifteenths are 11 fifteenths. The size of the pieces stays the same.", "آخر میں نیچے والے عدد جمع کیے", "5 پندرھویں اور 6 پندرھویں مل کر 11 پندرھویں ہیں۔ ٹکڑوں کا سائز وہی رہتا ہے۔"),
    Mistake(33474, "Division", "Thinks sharing means dividing", "You divide to find what is shared (divides 2/3 by 1/3).", "A third OF two thirds: the word OF means multiply here.", "بانٹنے کو تقسیم سمجھا", "دو تہائی کا ایک تہائی: یہاں \"کا\" کا مطلب ضرب ہے۔"),
    Mistake(33474, "Subtraction", "Thinks eaten means take away", "He ate 1/3, so take 1/3 away from 2/3 (subtracts).", "Robert eats a third OF SALLY'S PIECE, not a third of the cake. And the question asks what he ate, not what is left.", "کھانے کو تفریق سمجھا", "رابرٹ سیلی کے ٹکڑے کا ایک تہائی کھاتا ہے، پورے کیک کا نہیں۔ اور سوال یہ ہے کہ اس نے کتنا کھایا، یہ نہیں کہ کتنا بچا۔"),
    Mistake(76870, "Definition", "Every polygon has 5 or 6 sides", "A regular polygon has 5 (or 6) sides (wrong meaning of polygon).", "Polygon means any shape with straight sides. Regular means that all its sides and angles are equal.", "کثیر الاضلاع کا غلط مطلب", "کثیر الاضلاع کوئی بھی سیدھے کناروں والی شکل ہے۔ منتظم کا مطلب ہے تمام ضلعے اور زاویے برابر ہوں۔"),
    Mistake(76870, "Interior", "Looks for a multiple of 180", "144 times 5 is 720, so it has 5 sides (uses the angle sum in the wrong way).", "Use the outside angle: 180 − 144. All the outside angles together make 360.", "زاویوں کا مجموعہ غلط لگایا", "بیرونی زاویہ نکالیں: 180 − 144۔ تمام بیرونی زاویے مل کر 360 بنتے ہیں۔"),
    Mistake(76870, "Unknowable", "Thinks it cannot be known", "Only one angle is shown, so there is not enough information.", "In a regular polygon all angles are equal, so one angle tells you all of them.", "سمجھا کہ معلومات کم ہیں", "منتظم کثیر الاضلاع میں تمام زاویے برابر ہوتے ہیں، اس لیے ایک زاویہ سب کچھ بتا دیتا ہے۔"),
    Mistake(89443, "Positive", "Two minuses make the answer positive", "Two negatives make a positive, so the answer is positive.", "Only the two minus signs next to each other change: −(−5) becomes +5. The −8 stays negative.", "دو منفی سے جواب مثبت سمجھا", "صرف ساتھ ساتھ آنے والے دو منفی نشان بدلتے ہیں: −(−5) بنتا ہے +5۔ پہلا −8 منفی ہی رہتا ہے۔"),
    Mistake(89443, "Tacking", "Sticks a minus on at the end", "8 take away 5 is 3 (or 8 add 5 is 13), then put a minus in front.", "Start on the number line at −8 and move. Which way do you go when you take away a negative?", "آخر میں منفی لگا دیا", "عددی خط پر −8 سے شروع کریں۔ منفی عدد نکالنے پر آپ کس طرف جائیں گے؟"),
    Mistake(91695, "Firstterm", "Multiplies the first pattern", "Pattern 1 has 6 dots, so pattern 6 has 6 times 6, which is 36.", "Look at what is added from one pattern to the next. Count on step by step.", "پہلے عدد کو ضرب دے دی", "دیکھیں کہ ہر اگلی شکل میں کتنا اضافہ ہوتا ہے۔ ایک ایک کر کے آگے گنیں۔"),
    Mistake(91695, "Wrong term", "Finds the wrong pattern number", "It goes up by 4, so the next one is 22 (finds pattern 5 instead of 6).", "22 is pattern 5. Write the pattern number next to each total, and go one step more.", "غلط نمبر کی شکل نکالی", "22 تو پانچویں شکل ہے۔ ہر مجموعے کے ساتھ شکل کا نمبر لکھیں اور ایک قدم آگے جائیں۔"),
    Mistake(104665, "Base rate", "Finds one person and stops", "192 divided by 3 is 64 (divides by the number of people and stops).", "12 people do the same work together. How many times as many as 3 is that?", "ایک قدم پر رک گیا", "12 لوگ مل کر وہی کام کرتے ہیں۔ یہ 3 سے کتنے گنا زیادہ لوگ ہیں؟"),
    Mistake(104665, "Multiplying by 4", "More people, more time", "12 people is 4 times as many, so 192 times 4 is 768 (multiplies).", "More people finish the same wall sooner, so the time must get smaller.", "زیادہ لوگ، زیادہ وقت سمجھا", "زیادہ لوگ وہی دیوار جلدی بنائیں گے، اس لیے وقت کم ہونا چاہیے۔"),
    Mistake(109465, "Certainty", "Rounds 0.9 to certain", "0.9 is nearly 1, so it is certain.", "Only exactly 1 is certain. 0.9 leaves room for it not to happen.", "0.9 کو یقینی سمجھا", "صرف پورا 1 یقینی ہوتا ہے۔ 0.9 میں نہ ہونے کی گنجائش باقی ہے۔"),
    Mistake(109465, "Scale", "Thinks 0.9 is small", "0.9 is less than 1 (or out of 100), so it is unlikely.", "Probability goes from 0 to 1, so 0.9 is near the top: 9 times out of 10.", "0.9 کو چھوٹا سمجھا", "امکان 0 سے 1 تک ہوتا ہے، اس لیے 0.9 سب سے اوپر کے قریب ہے: 10 میں سے 9 بار۔"),
]
BY_KEY = {(m.q, m.code): m for m in MISTAKES}

# The wrong option that each mistake leads to. Worked out by hand from the questions, not taken from the answers:
# this is what the writer of a multiple-choice question knows.
LEADS_TO = {
    (31772, "Incomplete"): ("3/9",), (31772, "WNB"): ("3/6",),
    (31774, "FlipChange"): ("3", "1/3"), (31774, "Mult"): ("3", "6/2"), (31774, "SwapDividend"): ("3", "6/2"),
    (31777, "Incomplete"): ("24",), (31777, "Irrelevant"): ("60",), (31777, "Wrong Fraction"): ("48",),
    (31778, "Additive"): ("4",), (31778, "Irrelevant"): ("3",), (31778, "WNB"): ("9",),
    (32829, "Adding terms"): ("22",), (32829, "Inverse operation"): ("48",), (32829, "Not variable"): ("4",),
    (32833, "Duplication"): ("10/15",), (32833, "Inversion"): ("2/15",), (32833, "Wrong Operation"): ("5 2/3",),
    (32835, "Ignores zeroes"): ("6.079",), (32835, "Longer is bigger"): ("6.0001",), (32835, "Shorter is bigger"): ("6",), (32835, "Whole numbers larger"): ("6",),
    (33471, "Incomplete"): ("3",), (33471, "Wrong fraction"): ("9",),
    (33472, "Adding across"): ("3/8",), (33472, "Denominator-only change"): ("3/15",), (33472, "Incorrect equivalent fraction addition"): ("11/30",),
    (33474, "Division"): ("2/3 ÷ 1/3",), (33474, "Subtraction"): ("2/3-1/3",),
    (76870, "Definition"): ("5", "6"), (76870, "Interior"): ("5", "6"), (76870, "Unknowable"): ("Not enough information",),
    (89443, "Positive"): ("13", "3"), (89443, "Tacking"): ("-13",),
    (91695, "Firstterm"): ("36",), (91695, "Wrong term"): ("22",),
    (104665, "Base rate"): ("64 hours",), (104665, "Multiplying by 4"): ("768 hours",),
    (109465, "Certainty"): ("Certain",), (109465, "Scale"): ("Unlikely",),
}
# Two mistakes can lead to the same option; the writer of the question expects this one.
FIRST_GUESS = {(31774, "3"): "Mult", (31774, "6/2"): "Mult", (31774, "1/3"): "FlipChange", (32835, "6"): "Whole numbers larger", (76870, "5"): "Definition", (76870, "6"): "Definition"}


def mistakes_of(q: int) -> list[Mistake]:
    return [m for m in MISTAKES if m.q == q]


def by_option(q: int, option: str) -> str:
    """What the writer of the question expects behind an option (plain text), without reading any reason."""
    if option == QUESTIONS[q].right:
        return "Correct"
    if (q, option) in FIRST_GUESS:
        return FIRST_GUESS[(q, option)]
    return next((m.code for m in mistakes_of(q) if option in LEADS_TO[(q, m.code)]), "Unclear")


def name_of(q: int, label: str) -> str:
    return {"Correct": "Correct reasoning", "Unclear": "Cannot tell from this reason"}.get(label) or BY_KEY[(q, label)].name


# ------------------------------------------------------------------------------------------------ check questions
def _f(x) -> str:
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _shape(r, code):
    while True:
        n = r.choice([6, 8, 10, 12, 15, 16, 20])
        u = r.randint(2, n - 2)
        if gcd(u, n) > 1 and n - u != u:
            break
    wrong = (f"{u}/{n}",) if code == "Incomplete" else (f"{u}/{n - u}",)
    return Probe(f"A bar is cut into {n} equal parts. {n - u} of them are shaded. What fraction of the bar is NOT shaded? Simplest form.", _f(Fraction(u, n)), wrong, f"{u} of the {n} parts are not shaded: {u}/{n} = {_f(Fraction(u, n))}.")


def _divide(r, code):
    while True:
        a, k = r.choice([2, 3, 4, 5]), r.choice([2, 3, 4, 5])
        if (a, a * k) != (2, 6):
            break
    b = a * k
    wrong = (str(k), f"1/{k}") if code == "FlipChange" else (str(k), f"{b}/{a}")
    return Probe(f"Calculate 1/{a} ÷ {b}", f"1/{a * b}", wrong, f"1/{a} ÷ {b} = 1/{a} × 1/{b} = 1/{a * b}.")


def _part(r, code, rest=False):
    while True:
        p, q = r.choice([(2, 5), (3, 5), (3, 7), (5, 7), (4, 7), (3, 8), (5, 8), (4, 9), (5, 9), (7, 10), (3, 10)])
        n = q * r.randint(3, 12)
        if (p, q, n) not in {(3, 5, 120), (3, 8, 24)}:
            break
    one, part, other = n // q, n * p // q, n * (q - p) // q
    if rest:
        text, right, wrong = f"A bag has {n} balls, black or white. {p}/{q} of them are black. How many are WHITE?", other, part
        steps = f"{q - p}/{q} are white: {n} ÷ {q} = {one}, {one} × {q - p} = {other}."
    else:
        text, right, wrong = f"A shop has {n} pens, red or blue. {p}/{q} of them are red. How many are RED?", part, other
        steps = f"{n} ÷ {q} = {one}, {one} × {p} = {part}."
    w = {"Incomplete": (str(one),), "Irrelevant": ()}.get(code, (str(wrong),))
    return Probe(text, str(right), w, steps)


def _equivalent(r, code):
    while True:
        s, t = r.choice([(2, 3), (3, 4), (2, 5), (3, 5), (4, 5), (2, 7), (3, 7), (5, 6), (5, 8)])
        k1, k2 = r.sample([2, 3, 4, 5], 2)
        b, c, d, a = t * k1, s * k2, t * k2, s * k1
        add = c - (d - b)
        if add > 0 and add != a and (b, c, d) != (10, 9, 15):
            break
    wrong = {"Additive": (str(add),), "WNB": (str(c),)}.get(code, ())
    return Probe(f"A/{b} = {c}/{d}. What is the value of A?", str(a), wrong, f"{c}/{d} = {s}/{t}, and {s}/{t} = {a}/{b}.")


def _equation(r, code):
    while True:
        a = r.randint(2, 9)
        g = a * r.randint(1, 9 // a)
        if (a, g) != (2, 4):
            break
    n = 10 * a + g
    y = n // a
    wrong = {"Adding terms": (str(n - a),), "Inverse operation": (str(n * a),), "Not variable": (str(g),)}[code]
    return Probe(f"{a}y = {n}. What is the value of y?", str(y), wrong, f"{a}y means {a} × y, so y = {n} ÷ {a} = {y}.")


def _times(r, code):
    while True:
        q = r.choice([3, 4, 5, 7, 8])
        p, n = r.randint(2, q - 1), r.randint(2, 6)
        if gcd(p, q) == 1 and n != q and (p, q, n) != (2, 3, 5):
            break
    wrong = {"Duplication": (f"{p * n}/{q * n}",), "Inversion": (f"{p}/{q * n}",), "Wrong Operation": (f"{n} {p}/{q}",)}[code]
    return Probe(f"Calculate {p}/{q} × {n}", _f(Fraction(p * n, q)), wrong, f"{n} lots of {p}/{q}: {p} × {n} = {p * n}, so {p * n}/{q} = {_f(Fraction(p * n, q))}.")


def _decimals(r, code):
    w = r.choice([2, 3, 4, 5, 7, 8, 9])
    d = r.randint(1, 4)
    xy = r.randint(10 * d + 11, 98)
    z = r.randint(1, 9)
    right, zero, longest = f"{w}.{d}", f"{w}.0{xy}", f"{w}.000{z}"
    opts = [str(w), right, zero, longest]
    r.shuffle(opts)
    wrong = {"Ignores zeroes": (zero,), "Longer is bigger": (longest,), "Shorter is bigger": (str(w),), "Whole numbers larger": (str(w),)}[code]
    return Probe("Which number is the greatest? " + ", ".join(opts), right, wrong, f"All have {w} ones. {right} has {d} tenths, the others have 0 tenths.")


def _addfractions(r, code):
    while True:
        a, b = r.choice([(2, 3), (2, 5), (3, 4), (3, 5), (4, 5), (2, 7), (3, 7), (4, 7)])
        p = r.randint(1, b - 1)
        right = Fraction(1, a) + Fraction(p, b)
        wrong = {"Adding across": f"{1 + p}/{a + b}", "Denominator-only change": f"{1 + p}/{a * b}", "Incorrect equivalent fraction addition": f"{b + p * a}/{2 * a * b}"}[code]
        if right < 1 and Fraction(wrong) != right and (a, p, b) != (3, 2, 5) and gcd(p, b) == 1:
            break
    return Probe(f"1/{a} + {p}/{b} =", _f(right), (wrong,), f"{b}/{a * b} + {p * a}/{a * b} = {b + p * a}/{a * b}" + (f" = {_f(right)}." if gcd(b + p * a, a * b) > 1 else "."))


def _ofpart(r, code):
    while True:
        p, q = r.choice([(2, 3), (3, 4), (3, 5), (4, 5), (5, 6)])
        s, t = r.choice([(1, 2), (1, 3), (1, 4), (2, 5)])
        A, B = Fraction(p, q), Fraction(s, t)
        wrong = A - B if code == "Subtraction" else A / B
        if A > B and wrong != A * B and (A, B) != (Fraction(2, 3), Fraction(1, 3)):
            break
    return Probe(f"Ali has {p}/{q} of a pizza. Sara eats {s}/{t} of Ali's piece. What fraction of the WHOLE pizza did Sara eat?", _f(A * B), (_f(wrong),), f"{s}/{t} of {p}/{q} = {s}/{t} × {p}/{q} = {_f(A * B)}.")


def _polygon(r, code):
    n = r.choice([8, 12, 18, 20])
    x = 180 - 360 // n
    m = next(k for k in range(3, 60) if k * x % 180 == 0)
    wrong = {"Definition": ("5", "6"), "Interior": (str(m),), "Unknowable": ("not enough information", "cannot be known")}[code]
    return Probe(f"Each angle of a regular polygon is {x}°. How many sides does it have?", str(n), wrong, f"Outside angle 180 − {x} = {180 - x}, and 360 ÷ {180 - x} = {n}.")


def _negatives(r, code):
    while True:
        a, b = r.randint(2, 12), r.randint(2, 12)
        if a != b and (a > b if code == "Positive" else a < b) and (a, b) != (8, 5):
            break
    right = b - a
    wrong = (str(a + b), str(a - b)) if code == "Positive" else (str(-(b - a)), str(-(a + b)))
    return Probe(f"(−{a}) − (−{b}) =", str(right), wrong, f"(−{a}) − (−{b}) = −{a} + {b} = {right}.")


def _pattern(r, code):
    while True:
        s, d, k = r.randint(3, 9), r.randint(2, 7), r.choice([6, 7])
        if s != d and (s, d) != (6, 4) and k * s != s + (k - 1) * d:
            break
    t = [s + i * d for i in range(4)]
    wrong = (str(k * s),) if code == "Firstterm" else tuple(dict.fromkeys((str(s + 4 * d), str(s + (k - 2) * d))))
    return Probe(f"Pattern 1 has {t[0]} dots, pattern 2 has {t[1]}, pattern 3 has {t[2]}, pattern 4 has {t[3]}. How many dots are in pattern {k}?", str(s + (k - 1) * d), wrong, f"It goes up by {d}. Pattern {k}: {s} + {k - 1} × {d} = {s + (k - 1) * d}.")


def _workers(r, code):
    while True:
        p, m = r.choice([2, 3, 4, 5]), r.choice([2, 3, 4])
        h = p * m * r.randint(2, 9)
        if p != m and (p, m, h) != (3, 4, 192):
            break
    wrong = (str(h // p),) if code == "Base rate" else (str(h * m),)
    return Probe(f"{p} people paint a school in {h} hours. How many hours do {p * m} people need?", str(h // m), wrong, f"{p * m} people are {m} times as many, so {h} ÷ {m} = {h // m} hours.")


def _chance(r, code):
    v, word = r.choice([("0.95", "likely"), ("0.85", "likely"), ("0.8", "likely")] if code == "Scale" else [("0.95", "likely"), ("0.98", "likely"), ("0.97", "likely")])
    wrong = ("unlikely", "impossible") if code == "Scale" else ("certain",)
    return Probe(f"The probability of rain is {v}. Which word fits best: impossible, unlikely, likely or certain?", word, wrong, f"{v} is close to 1 but not 1, so rain is likely.")


_MAKE = {31772: _shape, 31774: _divide, 31777: _part, 31778: _equivalent, 32829: _equation, 32833: _times, 32835: _decimals, 33471: lambda r, c: _part(r, c, rest=True), 33472: _addfractions, 33474: _ofpart, 76870: _polygon, 89443: _negatives, 91695: _pattern, 104665: _workers, 109465: _chance}


def check_question(q: int, code: str, seed: int = 0) -> Probe:
    return _MAKE[q](random.Random(f"{q}|{code}|{seed}"), code)


def value(s: str):
    """The number in a typed answer (12, 3/8, 2 1/2, 0.5, −3), or None."""
    s = s.strip().lower().replace("−", "-").replace("–", "-").replace("hours", "").replace("hour", "").strip()
    m = re.fullmatch(r"(-?)(\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if m and int(m[4]):
        x = int(m[2]) + Fraction(int(m[3]), int(m[4]))
        return -x if m[1] else x
    m = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", s)
    if m and int(m[2]):
        return Fraction(int(m[1]), int(m[2]))
    try:
        return Fraction(s) if re.fullmatch(r"-?\d*\.?\d+", s) else None
    except ValueError:
        return None


def judge(p: Probe, answer: str) -> str:
    """'right', 'same' (the wrong idea is still there) or 'other'."""
    clean = re.sub(r"\s+", " ", answer.strip().lower().replace("−", "-"))
    nospace = clean.replace(" ", "")
    if nospace in {w.lower().replace(" ", "") for w in p.wrong}:
        return "same"
    if nospace == p.right.lower().replace(" ", ""):
        return "right"
    v, r = value(answer), value(p.right)
    simplest = "simplest form" in p.text.lower()
    if v is not None and r is not None:
        if v == r:
            return "other" if simplest and nospace != p.right else "right"
        if any(value(w) == v for w in p.wrong):
            return "same"
    return "other"
