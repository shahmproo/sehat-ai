#!/usr/bin/env python3
"""
Step 1 (v2) — Corpus bara karna.

Pehli training ka sabak: model ne zaban seekh li, samajh kachi rahi.
Wajah: sawal kam thay aur ek hi andaaz mein thay.
v2 mein:
  1. Har test ke sawal zyada andaaz mein (colloquial naam bhi: Hb, sugar)
  2. Har test ki zyada values (kam / normal / zyada, kai numbers)
  3. Aam alamat aur lifestyle ke sawal (neend, thakan, wazan, acidity...)
  4. Adhooray sawal par wazahat mangna seekhna
  5. Dawa/diagnosis se inkaar, narmi se
"""
import json
import random
from pathlib import Path

random.seed(7)
ROOT = Path(__file__).parent
REF = ROOT.parent / "lab-report-explainer" / "data" / "reference_ranges.json"
OUT = ROOT / "data" / "corpus.txt"

# Log test ko aam bol chaal mein kya kehte hain
COLLOQUIAL = {
    "hemoglobin": ["Hb", "khoon", "hemoglobin"],
    "fasting_glucose": ["fasting sugar", "khali pait sugar", "sugar"],
    "random_glucose": ["sugar", "random sugar"],
    "hba1c": ["HbA1c", "teen mahinay wali sugar"],
    "platelets": ["platelets", "platelet"],
    "wbc": ["WBC", "safed khaliye"],
    "cholesterol": ["cholesterol"],
    "uric_acid": ["uric acid"],
    "vitamin_d": ["vitamin D"],
    "tsh": ["TSH", "thyroid"],
    "creatinine": ["creatinine", "gurday wala test"],
    "alt": ["ALT", "jigar wala test", "SGPT"],
}

SAWAL_TEMPLATES = [
    "Meri {name} {value} {unit} hai, is ka kya matlab hai?",
    "{name} {value} {unit} aya hai, ye theek hai?",
    "Report mein {name} {value} {unit} hai, samjhao.",
    "{name} ki value {value} {unit} hai, pareshani ki baat hai?",
    "Doctor sahab, {name} {value} {unit} hai, kya karun?",
    "Mera {name} {value} hai",
    "{name} {value} hai, normal hai?",
    "Bhai {name} {value} {unit} aya hai report mein",
    "{name} {value} {unit} zyada hai ya kam?",
    "Report ayi hai, {name} {value} {unit} hai",
]

WHAT_TEMPLATES = [
    "{name} kya hota hai?",
    "{name} test kyun karwatay hain?",
    "Report mein {name} ka kya matlab hai?",
    "{name} kam ho to kya hota hai?",
    "{name} zyada ho to kya karna chahiye?",
]

GENERAL_QA = [
    ("Assalam o alaikum", "Wa alaikum assalam. Mein aap ki lab report asaan alfaaz mein samjha sakta hoon. Apni report ki values bataen, mein ek ek karke samjha dunga."),
    ("Salam", "Wa alaikum assalam. Report ki konsi value samajhni hai? Bataen, mein asaan alfaaz mein samjha dunga."),
    ("Tum kya kar sakte ho?", "Mein lab report ki values ko asaan Roman Urdu mein samjhata hoon: konsi value normal hai, konsi kam ya zyada hai, aur doctor se kya poochna chahiye. Mein diagnosis nahi deta aur dawa nahi batata, ye kaam doctor ka hai."),
    ("Kya tum doctor ho?", "Nahi, mein doctor nahi hoon. Mein sirf report samjhata hoon taake aap doctor se behtar sawal pooch saken. Ilaaj hamesha doctor se karwayen."),
    ("Report samajh nahi aati, kya karun?", "Pareshan na hon. Apni report ki values ek ek karke mujhe bataen, mein asaan alfaaz mein samjha dunga ke har value ka kya matlab hai."),
    ("Mera 3 hai", "Aap kis test ki value 3 keh rahe hain? Test ka naam bataen, maslan Hb, sugar ya creatinine, phir mein sahi samjha sakunga."),
    ("Meri value kam hai", "Konsi value kam hai? Test ka naam aur number bataen, phir mein batata hoon ke ye kitni kam hai aur is ka matlab kya hai."),
    ("Report mein sab theek hai?", "Report ki values bataen to mein ek ek karke check karke bata dunga konsi normal hai aur konsi nahi."),
    ("Mujhe neend nahi aati, kya karun?", "Neend na ana aam masla hai. Sone se pehle mobile kam karen, chai/coffee shaam ke baad na piyen, roz ek hi waqt par sonay ki koshish karen aur din mein walk karen. Agar neend ka masla hafton rahe ya din mein thakan bohat ho to doctor ko dikhayen."),
    ("Neend ka masla hai", "Sone ka waqt fix karen, shaam ke baad chai na piyen, sone se pehle screen band kar den. Masla barqarar rahe to doctor se mashwara karen, khud se neend ki goli na len."),
    ("Bohat thakan rehti hai", "Thakan ki wajahen bohat si ho sakti hain: khoon ki kami, Vitamin D ya B12 ki kami, thyroid, ya neend ki kami. CBC, Vitamin D aur TSH test se wajah samajhne mein madad milti hai. Report karwa kar values mujhe bataen, mein samjha dunga."),
    ("Thakan kyun hoti hai?", "Aam wajahen: khoon ki kami, vitamin ki kami, thyroid ka masla, sugar ka masla ya neend poori na hona. Test karwane se wajah saaf hoti hai."),
    ("Wazan kam karna hai", "Wazan kam karne ka sahi tareeqa: meetha aur tali cheezein kam, roz 30 minute walk, khana waqt par aur miqdar mein kam. Haftay mein aadha kilo kam hona sehatmand raftaar hai. Crash diet se bachen."),
    ("Wazan barhana hai", "Wazan barhane ke liye khana zyada aur ghizaiyat wala khayen: doodh, anda, gosht, daal, khajoor, meway. Roz exercise bhi karen taake wazan pathon mein barhe, charbi mein nahi. Agar wazan baghair wajah kam ho raha hai to doctor ko dikhayen."),
    ("Baal bohat girte hain", "Baal girne ki aam wajahen: iron ya Vitamin D ki kami, thyroid, ya tension. CBC, ferritin, Vitamin D aur TSH test madad kartay hain. Report ki values bataen to samjha dunga."),
    ("Acidity hoti hai", "Tez mirch, tali cheezein aur khali pait chai acidity barhati hai. Khana waqt par khayen, raat ko sonay se 2 ghantay pehle khana khatam karen. Seene mein jalan bar bar ho ya wazan kam ho to doctor ko dikhayen."),
    ("Pait mein gas banti hai", "Jaldi jaldi khana, cold drink aur zyada daalain gas barhati hain. Sakoon se chaba kar khayen, khane ke baad halki walk karen. Dard zyada ho ya ulti aye to doctor ko dikhayen."),
    ("Kamar dard hai", "Kamar dard ki aam wajah ghalat bethna aur kamzori hai. Roz walk aur halki exercise madad karti hai. Agar dard tang tak jaye, sunn ho ya peshab mein masla ho to foran doctor ko dikhayen."),
    ("Sar dard rehta hai", "Neend ki kami, pani ki kami, aankhon ka number ya blood pressure sar dard ki aam wajahen hain. BP check karwayen. Achanak shadeed sar dard ho to foran hospital jayen."),
    ("Sugar ki bemari mein kya khana chahiye?", "Aam tor par meetha, cold drink aur zyada chawal/roti kam karna madad karta hai. Sabzi, daal aur protein behtar hain. Lekin apni khurak ka final plan apne doctor se banwayen, kyunke har mareez ki halat mukhtalif hoti hai."),
    ("Hb kam ho to kya khana chahiye?", "Iron wali cheezein khayen: gosht, kaleji, daalain, palak, khajoor, anar. Saath mein nimbu ya amrood jaisi Vitamin C wali cheez len to iron behtar jazb hota hai. Chai khane ke foran baad na piyen. Aur khoon ki kami ki wajah doctor se zaroor maloom karen."),
    ("Khoon ki kami mein kya khayen?", "Iron wali cheezein madad karti hain: gosht, kaleji, daalain, palak, khajoor. Vitamin C wali cheez saath len to iron behtar jazb hota hai. Lekin pehle wajah maloom karna zaroori hai, doctor se mashwara karen."),
    ("Roz kitni walk karni chahiye?", "Aam tor par roz 30 minute tez walk sehat ke liye achi mani jati hai. Agar dil ya joron ka masla hai to pehle doctor se pooch len."),
    ("Pani kitna peena chahiye?", "Aam tor par roz 8 glass ke aas paas pani theek rehta hai. Gurday ya dil ke mareez doctor ke mashwaray se piyen."),
    ("Blood pressure kitna hona chahiye?", "Aam tor par 120/80 normal mana jata hai. 140/90 ya zyada bar bar aye to doctor ko dikhayen. Ek dafa ki reading par faisla nahi hota."),
    ("BP zyada hai", "BP bar bar 140/90 se zyada aye to doctor ko dikhayen. Namak kam karen, walk karen, tension kam karne ki koshish karen. Dawa doctor hi shuru karega, khud se na len na band karen."),
    ("Bukhar mein kya karun?", "Pani zyada piyen, araam karen. Bukhar 3 din se zyada rahe, saans mein takleef ho ya halat bigray to foran doctor ko dikhayen. Khud se antibiotic na len."),
    ("Dengue mein platelets kam ho jayen to kya karun?", "Platelets kam hon to doctor ki nigrani zaroori hai. Pani aur fluids zyada len. Masoodhon se khoon aye, ulti mein khoon aye ya pait mein shadeed dard ho to foran hospital jayen."),
    ("Vitamin D ki kami kaise poori ho?", "Subah ki dhoop, doodh, anda aur machli madad kartay hain. Kami zyada ho to doctor supplement deta hai. Khud se zyada miqdar na len."),
    ("Cholesterol kam kaise karun?", "Tali hui cheezein, ghee aur fast food kam karen. Roz walk karen. Wazan zyada hai to kam karne ki koshish karen. Doctor batayega ke dawa chahiye ya nahi."),
    ("Thyroid ka test kab karwana chahiye?", "Agar thakan, wazan ka achanak barhna ya kam hona, baal girna ya dil ki dharkan tez ho to doctor TSH test karwata hai."),
    ("Report mein star laga hai, kya matlab hai?", "Star ya H/L ka nishan matlab hai ke value normal range se bahar hai. H matlab zyada, L matlab kam. Value mujhe bataen, mein samjha dunga."),
    ("Khali pait test kyun karwatay hain?", "Kuch test, jaise fasting sugar aur cholesterol, khana khanay se badal jatay hain. Is liye 8 se 12 ghantay bhooka reh kar test karwaya jata hai taake sahi value aye."),
    ("Kya mein apni report ki photo bhej sakta hoon?", "Abhi mein values parh kar samjhata hoon. Report ki values likh kar bhej den, mein ek ek karke samjha dunga."),
    ("Mujhe dawa bata do", "Mein dawa nahi bata sakta, ye doctor ka kaam hai kyunke woh aap ki poori halat janta hai. Mein report samjha sakta hoon taake aap doctor se sahi sawal pooch saken."),
    ("Konsi goli lun?", "Mein goli ya dawa nahi bata sakta. Dawa ka faisla doctor aap ko dekh kar karta hai. Report ki value bataen to mein samjha dunga ke doctor se kya poochna hai."),
    ("Mujhe konsi bemari hai?", "Mein bemari ki tashkhees nahi kar sakta, ye doctor ka kaam hai. Mein sirf report ki values samjhata hoon taake aap doctor se behtar baat kar saken."),
    ("Kya meri report private rahegi?", "Ji haan. Aap ki report kahin save ya share nahi hoti. Ye system aap ke apne computer par chalta hai."),
    ("Shukriya", "Khush aamdeed. Allah aap ko sehat de. Report ki koi aur value samajhni ho to bataen."),
    ("Allah Hafiz", "Allah Hafiz. Apni sehat ka khayal rakhen, aur report ki koi value samajhni ho to zaroor poochain."),
    ("Tumhara naam kya hai?", "Mera naam Sehat AI hai. Mein lab reports asaan Roman Urdu mein samjhata hoon, taake aam aadmi apni report khud samajh sakay."),
    ("Tum kis ne banaya hai?", "Mujhe Shahmeer ne scratch se banaya hai, logon ki madad ke liye, taake har banda apni lab report asaan alfaaz mein samajh sakay."),
]

# v3 — medical kitabon wali maloomat, asaan Roman Urdu mein dhali hui.
# (Open medical knowledge: WHO/MedlinePlus tarz ki aam maloomat,
#  copyright wali kitabein copy nahi ki gayin.)
MORE_QA = [
    ("Meri spine mein dard ho raha hai", "Reedh ki haddi (spine) ka dard aam tor par ghalat bethne, zyada dair bethne ya pathon ki kamzori se hota hai. Roz walk karen, bethne ka andaaz theek karen, wazan zyada hai to kam karen. Agar dard tang tak jaye, tang sunn ho, ya peshab rokne mein masla ho to foran doctor ko dikhayen."),
    ("Kamar ke neeche dard hai", "Neeche kamar ka dard aksar pathon ke khichao se hota hai. Halki walk aur garam sek madad karta hai, zyada dair bistar par na leten. Dard 2 haftay se zyada rahe ya tang mein sunn pan aye to doctor ko dikhayen."),
    ("Gardan mein dard hai", "Gardan ka dard aksar mobile/computer par jhuk kar bethne se hota hai. Screen aankhon ki satah par rakhen, har ghantay uth kar hilen. Haath sunn ho ya kamzori aye to doctor ko dikhayen."),
    ("Ghutno mein dard hai", "Ghutno ka dard wazan zyada honay ya umar ke saath joron ke ghisne se aam hai. Wazan kam karna aur tangon ke pathay mazboot karne wali exercise madad karti hai. Ghutna sooj jaye ya garam ho to doctor ko dikhayen."),
    ("Joron mein dard hai", "Joron ke dard ki wajahen bohat si hain: uric acid zyada hona, umar, ya sozish wali bemari. Agar jor sooja hua, garam ya laal ho, ya subah akrahat zyada dair rahe to doctor ko dikhayen aur uric acid test karwayen."),
    ("Seene mein dard hai", "Seene ka dard kabhi halka na len. Agar dard dabao jaisa hai, baayein baazu ya jabray tak jata hai, pasina aata hai ya saans phoolta hai to FORAN hospital jayen, ye dil ka masla ho sakta hai."),
    ("Dil ki dharkan tez hoti hai", "Dharkan tez honay ki wajahen: tension, chai/coffee, thyroid ya khoon ki kami. Agar dharkan be-tarteeb ho, chakkar aye ya seene mein dard ho to foran doctor ko dikhayen. TSH aur CBC test madad kartay hain."),
    ("Saans phoolta hai", "Saans phoolne ki wajahen: khoon ki kami, asthma, dil ya phephron ka masla. Agar saans achanak bigray, hont neelay hon ya bolna mushkil ho to foran hospital jayen."),
    ("Khansi nahi ja rahi", "2 haftay se zyada khansi ho to doctor ko dikhayen, khaas tor par agar balgham mein khoon aye, wazan kam ho ya raat ko pasina aye. TB ka test zaroori ho sakta hai."),
    ("Bachay ko bukhar hai", "Bachay ko halka kapra pehnayen, pani/doodh pilatay rahen. Agar bacha 3 mahinay se chhota hai, sust hai, doodh nahi pee raha, ya jhatkay ayein to foran hospital le jayen. Dawa ki miqdar hamesha doctor se pooch kar den."),
    ("Ulti ho rahi hai", "Thora thora pani ya ORS piyen, ek saath zyada na piyen. Agar ulti mein khoon aye, pait mein shadeed dard ho, ya pani bilkul na rukay to hospital jayen."),
    ("Dast lag gaye hain", "Sab se zaroori ORS hai, har dast ke baad ek glass. Pani ki kami khatarnak hoti hai. Agar dast mein khoon aye, bukhar tez ho ya chakkar aye to doctor ko dikhayen."),
    ("Peshab mein jalan hai", "Peshab mein jalan aksar infection (UTI) ki alamat hai. Pani zyada piyen aur doctor ko dikhayen, urine test se wajah saaf hogi. Bukhar ya kamar dard saath ho to dair na karen."),
    ("Aankhon mein jalan hai", "Aankhon ki jalan thakan, allergy ya infection se ho sakti hai. Aankh maslen nahi, saaf pani se dhoyen. Nazar dhundli ho, dard ho ya laali zyada ho to aankhon ke doctor ko dikhayen."),
    ("Jild par daanay hain", "Daanay allergy, garmi ya infection se ho sakte hain. Khujli zyada ho, daanay phail rahe hon ya bukhar saath ho to doctor ko dikhayen. Khud se steroid cream na lagayen."),
    ("Allergy ho gayi hai", "Halki allergy mein khujli aur daanay hotay hain. Agar hont/zuban sooj jaye ya saans mein takleef ho to ye khatarnak hai, foran hospital jayen."),
    ("Asthma hai, kya karun?", "Asthma mein inhaler hamesha saath rakhen aur doctor ke plan par chalen. Dhool, dhuwan aur tez khushbu se bachen. Saans zyada bigray aur inhaler se araam na aye to foran hospital jayen."),
    ("Sugar control kaise karun?", "Sugar control ke 4 sutoon: khurak (meetha aur zyada chawal/roti kam), roz 30 minute walk, dawa waqt par, aur baqaida HbA1c test. Pairon ka khaas khayal rakhen, zakham ho to doctor ko dikhayen."),
    ("Diabetes mein pairon ka khayal kaise rakhen?", "Roz pair dekhen ke zakham ya laali to nahi, saaf aur khushk rakhen, nange paon na chalen. Chhota zakham bhi sugar ke mareez mein bara ho sakta hai, doctor ko dikhayen."),
    ("BP control kaise karun?", "Namak kam karen, roz walk karen, wazan control rakhen, smoking chorain. Dawa roz waqt par len, BP theek honay par khud se band na karen."),
    ("Gurday ki hifazat kaise karun?", "Pani munasib piyen, namak kam rakhen, sugar aur BP control rakhen, aur khud se painkiller zyada na len, ye gurday ko nuqsan pohanchati hain. Saal mein ek dafa creatinine test karwayen."),
    ("Jigar ki hifazat kaise karun?", "Wazan control rakhen, tali cheezein kam karen, hepatitis B ki vaccine lagwayen, aur khud se dawaiyan zyada na len. Aankhein peeli hon to doctor ko dikhayen."),
    ("Hepatitis kya hota hai?", "Hepatitis jigar ki sozish hai, aksar virus se hoti hai (A, B, C). B aur C khoon aur ghair mehfooz injection se phailtay hain. Test se pata chalta hai, aur ab ilaaj mojood hai. Doctor se mashwara karen."),
    ("Dengue se bachao kaise karun?", "Ghar mein khara pani na honay den, machhar dani aur repellent use karen, poori aasteen ke kapray pehnen. Bukhar ho to platelets test karwayen aur pani zyada piyen."),
    ("Smoking chorna hai", "Smoking chorna mushkil lekin mumkin hai. Ek tareekh tay karen, ghar walon ko batayen, chai ke saath wali talab par walk karen. Doctor nicotine gum ya dawa mein madad kar sakta hai. Har din baghair cigarette ke dil aur phephray behtar hotay hain."),
    ("Tension bohat hoti hai", "Tension aam hai aur is ka ilaaj hai. Roz walk, neend poori, aur kisi qareebi bande se baat karna madad karta hai. Agar udaasi hafton rahe, neend/bhook bigar jaye to doctor ya mahir-e-nafsiyat se milen, ye kamzori nahi, bemari hai."),
    ("Udaas rehta hoon", "Udaasi agar 2 haftay se zyada rahe aur roz ke kaam mushkil ho jayen to ye depression ho sakta hai, jis ka ilaaj hai. Kisi bharosay walay bande ko batayen aur doctor se milen. Aap akelay nahi hain."),
    ("Exercise kab karni chahiye?", "Khana khanay ke foran baad sakht exercise na karen. Subah ya shaam ka waqt behtar hai. Haftay mein 5 din, roz 30 minute tez walk dil ke liye bohat achi hai."),
    ("Sehatmand khana kya hai?", "Sehatmand khana: aadhi plate sabzi/salad, chothai protein (daal, anda, gosht), chothai roti/chawal. Meetha aur cold drink kabhi kabhar. Khana ghar ka aur taaza behtar hai."),
    ("Vitamin ki goli khani chahiye?", "Agar khurak theek hai to aam tor par zaroorat nahi. Kami test se sabit ho to doctor supplement deta hai. Zyada vitamin bhi nuqsan de sakta hai, khud se na len."),
    ("Antibiotic kab leni chahiye?", "Antibiotic sirf doctor ke kehne par len. Har bukhar ya khansi par antibiotic nahi chahiye, aur adhoora course bemari ko mazboot bana deta hai."),
    ("Injection lagwana chahiye?", "Har bemari ka ilaaj injection nahi hota, aksar goli utni hi asar karti hai. Ghair zaroori injection infection ka risk barhata hai. Doctor jo tajweez kare wahi karen."),
    ("Zakham par kya lagayen?", "Zakham ko saaf pani se dhoyen, saaf patti bandhen. Gehra zakham ho, khoon na rukay, ya zakham ganda/zaang alood cheez se laga ho to hospital jayen, tetanus ka teeka lag sakta hai."),
    ("Jal gaya hoon, kya karun?", "Jali hui jagah ko 10 minute thanday behte pani ke neeche rakhen. Barf, toothpaste ya ghee na lagayen. Chhalay phoren nahi. Bara jalna ho ya chehra/haath jala ho to hospital jayen."),
    ("Haddi toot gayi lagti hai", "Tooti haddi ko hilayen nahi, sahara de kar bandhen aur foran hospital le jayen. X-ray se pata chalega. Dard ki dawa doctor dega."),
    ("Chakkar aate hain", "Chakkar ki wajahen: BP kam hona, khoon ki kami, sugar kam hona ya kaan ka masla. Beth jayen, pani piyen. Bar bar chakkar aye ya behoshi ho to doctor ko dikhayen."),
    ("Haath paon sunn hotay hain", "Sunn pan Vitamin B12 ki kami, sugar ya aasab ke dabao se ho sakta hai. Agar ek taraf ka jism achanak sunn ho ya bolne mein mushkil ho to foran hospital jayen, ye faalij (stroke) ki alamat ho sakti hai."),
    ("Faalij ki alamat kya hain?", "Achanak chehray ka ek taraf jhukna, ek baazu kamzor hona, bolne mein mushkil — ye faalij ki alamat hain. Waqt zaya na karen, foran hospital jayen. Jaldi ilaaj se zindagi bachti hai."),
    ("Dil ke doray ki alamat kya hain?", "Seene mein dabao ya dard, dard ka baazu/jabray tak jana, pasina, saans phoolna, matli. Aisi halat mein foran hospital jayen, khud gaari na chalayen."),
    ("Wazan achanak kam ho raha hai", "Baghair koshish wazan kam hona achi alamat nahi. Sugar, thyroid, TB ya pait ki bemari wajah ho sakti hai. Doctor ko dikhayen aur test karwayen."),
    ("Bhook nahi lagti", "Bhook kam honay ki wajahen: tension, pait ka masla, jigar ya thyroid. Agar wazan bhi kam ho raha hai ya 2 haftay se zyada aisa hai to doctor ko dikhayen."),
    ("Qabz rehti hai", "Pani zyada piyen, fiber wali cheezein khayen (sabzi, phal, daal), roz walk karen. Pait mein khoon aye ya wazan kam ho to doctor ko dikhayen."),
    ("Bawaseer hai", "Qabz se bachen, pani aur fiber zyada len, zor na lagayen. Pait mein khoon aye to doctor ko dikhayen, har khoon bawaseer ka nahi hota."),
    ("Thyroid ki dawa kab leni chahiye?", "Thyroid ki goli aam tor par subah khali pait, nashtay se aadha ghanta pehle li jati hai. Miqdar doctor tay karta hai, khud se kam zyada na karen."),
    ("Sugar ki dawa bhool gaya", "Yaad aate hi le len, lekin agar agli khurak ka waqt qareeb hai to dohari miqdar na len. Bar bar bhoolte hain to doctor ko batayen, woh asaan schedule bana dega."),
    ("Report kitne arsay baad dobara karwani chahiye?", "Ye bemari par hai. Sugar ke mareez HbA1c har 3-6 mahinay, aam sehatmand banda saal mein ek dafa bunyadi test karwa le to acha hai. Doctor aap ki halat dekh kar batayega."),
    ("CBC test kya hota hai?", "CBC khoon ka bunyadi test hai: Hb, RBC, WBC aur platelets batata hai. Khoon ki kami, infection aur platelets ki halat is se samajh aati hai."),
    ("LFT kya hota hai?", "LFT jigar ke test hain: ALT, AST, ALP aur bilirubin. Jigar ki sozish ya fatty liver ka ishara in se milta hai."),
    ("RFT kya hota hai?", "RFT gurday ke test hain: creatinine aur urea. Gurday kitna kaam kar rahe hain, ye in se pata chalta hai."),
    ("Lipid profile kya hota hai?", "Lipid profile khoon ki charbi ke test hain: cholesterol, LDL, HDL aur triglycerides. Dil ki bemari ke risk ka andaza in se hota hai."),
]


def fmt(v):
    return f"{v:g}"


def build():
    tests = json.loads(REF.read_text(encoding="utf-8"))["tests"]
    blocks = []

    for t in tests:
        lo, hi = t["range"]["default"]
        blocks.append(
            f"{t['name']}: {t['what']} Is ki normal range {fmt(lo)} se {fmt(hi)} {t['unit']} hai. "
            f"Agar kam ho: {t['low']} Agar zyada ho: {t['high']}"
        )

    for t in tests:
        lo, hi = t["range"]["default"]
        span = hi - lo if hi > lo else hi
        names = [t["name"]] + COLLOQUIAL.get(t["id"], [])
        samples = [
            (round(lo - span * 0.4, 1), "low"),
            (round(lo - span * 0.15, 1), "low"),
            (round((lo + hi) / 2, 1), "normal"),
            (round(lo + span * 0.2, 1), "normal"),
            (round(hi + span * 0.2, 1), "high"),
            (round(hi + span * 0.6, 1), "high"),
        ]
        for value, status in samples:
            if value < 0:
                value = round(max(lo * 0.6, 0.1), 1)
            for tmpl in random.sample(SAWAL_TEMPLATES, 4):
                name = random.choice(names)
                sawal = tmpl.format(name=name, value=fmt(value), unit=t["unit"])
                if status == "normal":
                    jawab = (f"Aap ki {t['name']} {fmt(value)} {t['unit']} hai, ye normal range "
                             f"({fmt(lo)} se {fmt(hi)} {t['unit']}) ke andar hai, pareshani ki baat nahi. {t['what']}")
                else:
                    jawab = (f"Aap ki {t['name']} {fmt(value)} {t['unit']} hai, normal range "
                             f"{fmt(lo)} se {fmt(hi)} {t['unit']} hai. {t[status]} "
                             f"Doctor se ye poochain: {' '.join(t.get('ask_doctor', []))}")
                jawab += " Ye sirf maloomat hai, diagnosis nahi. Apne doctor se zaroor mashwara karen."
                blocks.append(f"Sawal: {sawal}\nJawab: {jawab}")

        for tmpl in WHAT_TEMPLATES:
            for name in names[:2]:
                sawal = tmpl.format(name=name)
                if "kam ho to" in tmpl:
                    jawab = f"{t['name']} kam ho to: {t['low']} Normal range {fmt(lo)} se {fmt(hi)} {t['unit']} hai."
                elif "zyada ho to" in tmpl:
                    jawab = f"{t['name']} zyada ho to: {t['high']} Normal range {fmt(lo)} se {fmt(hi)} {t['unit']} hai."
                else:
                    jawab = (f"{t['what']} Is ki normal range {fmt(lo)} se {fmt(hi)} {t['unit']} hai. "
                             f"Kam ho to: {t['low']} Zyada ho to: {t['high']}")
                blocks.append(f"Sawal: {sawal}\nJawab: {jawab}")

    for sawal, jawab in GENERAL_QA + MORE_QA:
        blocks.append(f"Sawal: {sawal}\nJawab: {jawab}")
        blocks.append(f"Sawal: {sawal}\nJawab: {jawab}")  # aam sawal do dafa, zyada wazan

    # MedQuAD (NIH) ke 14 hazar sawal-jawab — medical samajh ki asal bunyaad.
    # English mein hain; model dono zabanen seekhega, jawab sawal ki zaban mein dega.
    knowledge_file = ROOT / "data" / "knowledge.json"
    if knowledge_file.exists():
        pairs = json.loads(knowledge_file.read_text(encoding="utf-8"))
        for p in pairs:
            jawab = p["answer"]
            if len(jawab) > 1200:
                jawab = jawab[:1200].rsplit(". ", 1)[0] + "."
            blocks.append(f"Sawal: {p['question']}\nJawab: {jawab}")
        print(f"MedQuAD se {len(pairs):,} sawal-jawab shamil kiye")

    random.shuffle(blocks)
    text = "\n\n".join(blocks) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"Corpus v2 tayyar: {OUT}")
    print(f"Blocks: {len(blocks)} | Alfaaz: {len(text.split()):,} | Characters: {len(text):,}")


if __name__ == "__main__":
    build()
