"""
Builds research/eval/dataset/questions_en.jsonl.

Questions are author-written lay-language scenarios. Gold act/section labels were
looked up in the parsed statute text in app/data (each section's text was inspected);
key_facts are short paraphrases of what that text says. They have NOT been verified by
a lawyer. Out-of-corpus questions (U*) concern topics no statute in the corpus governs.
"""

import json
from collections import Counter
from pathlib import Path

A = [  # category, question, [(act, section)], key facts
    ("criminal", "Two men on a bike grabbed my mobile phone from my hand while I was walking on the road and sped away. What offence is this and what is the punishment?", [("BNS", "304")], ["sudden or forcible seizing of movable property from a person is snatching", "imprisonment up to three years and fine"]),
    ("criminal", "What is the punishment for committing murder?", [("BNS", "103")], ["death or imprisonment for life, and fine", "group murder on grounds such as caste, race or religion is punishable the same way"]),
    ("criminal", "A man keeps calling me and saying he will kill me if I do not withdraw my complaint. What law applies?", [("BNS", "351")], ["threatening injury to person, reputation or property with intent to cause alarm is criminal intimidation"]),
    ("criminal", "A person took Rs 5 lakh from me promising a flat and later it turned out the flat does not exist. Which offence has he committed?", [("BNS", "318")], ["deceiving a person to dishonestly induce delivery of property is cheating"]),
    ("criminal", "A man keeps following my sister and messaging her even after she told him she is not interested. Is this a crime?", [("BNS", "78")], ["following a woman and contacting her repeatedly despite clear disinterest is stalking", "monitoring her internet or e-mail use is also stalking"]),
    ("criminal", "My in-laws and husband torture me mentally and physically for more dowry. Can I take legal action?", [("BNS", "85")], ["a husband or his relative who subjects a woman to cruelty is punishable", "imprisonment up to three years and fine"]),
    ("criminal", "A woman died of burns in her husband's house five years after marriage and her family says he demanded dowry. What offence is this?", [("BNS", "80")], ["death of a woman within seven years of marriage after cruelty for dowry is dowry death", "punishment of at least seven years, up to life imprisonment"]),
    ("criminal", "What is the minimum punishment for rape?", [("BNS", "64")], ["rigorous imprisonment not less than ten years, which may extend to life", "fine"]),
    ("criminal", "Someone posted false statements on social media to damage my reputation. Is that defamation?", [("BNS", "356")], ["making or publishing an imputation intending to harm reputation is defamation", "words, signs or visible representations count"]),
    ("criminal", "My neighbour walks into my house compound at night just to scare and insult my family. What offence is this?", [("BNS", "329")], ["entering property in another's possession with intent to intimidate, insult or annoy is criminal trespass", "trespass into a dwelling is house-trespass"]),
    ("criminal", "A speeding truck driver hit a pedestrian and the pedestrian died. What is the charge and punishment?", [("BNS", "106")], ["causing death by a rash or negligent act is punishable", "imprisonment up to five years and fine"]),
    ("criminal", "During a quarrel a man punched me and I was injured. What is the punishment for hurting someone?", [("BNS", "115")], ["voluntarily causing hurt", "imprisonment up to one year or fine up to ten thousand rupees, or both"]),
    ("criminal", "A stranger took my 12-year-old son away from our home without our permission. What offence is this?", [("BNS", "137")], ["taking or enticing a child out of the keeping of the lawful guardian without the guardian's consent is kidnapping from lawful guardianship"]),
    ("criminal", "Three people stopped me on the highway, threatened to hurt me and took my wallet. What crime is this?", [("BNS", "309")], ["theft or extortion accompanied by hurt or fear of instant hurt is robbery"]),
    ("criminal", "A man is threatening to leak my private photos unless I pay him money. What offence is this?", [("BNS", "308")], ["putting a person in fear of injury to dishonestly make them deliver property is extortion", "threatening to publish a defamatory libel unless money is paid is an example"]),
    ("criminal", "My business partner was entrusted with company money and spent it on himself. Which offence applies?", [("BNS", "316")], ["dishonestly misappropriating property entrusted to one is criminal breach of trust"]),
    ("criminal", "Someone deliberately broke the windows of my car out of anger. What offence is this?", [("BNS", "324")], ["causing destruction of or damage to property with intent to cause wrongful loss is mischief"]),
    ("women_child", "My manager keeps asking for sexual favours and showing me obscene videos at work. Is that an offence under criminal law?", [("BNS", "75")], ["demanding sexual favours or showing pornography against a woman's will is sexual harassment", "imprisonment up to three years or fine or both"]),
    ("criminal", "A girl died by suicide after her boyfriend kept pushing her to do it. Is he punishable?", [("BNS", "108")], ["abetting the commission of suicide", "imprisonment up to ten years and fine"]),
    ("criminal", "Someone made a fake property document with my signature to claim my land. What offence is that?", [("BNS", "336")], ["making a false document or electronic record to cause damage or support a claim is forgery", "punishment up to two years, or fine, or both for simple forgery"]),
    ("procedure", "The police station is refusing to register my complaint about a theft. How can an FIR be registered and can I send it online?", [("BNSS", "173")], ["information about a cognizable offence may be given orally or by electronic communication to the officer in charge of a police station", "oral information is written down, read over and signed", "electronic information must be signed within three days"]),
    ("procedure", "In which situations can the police arrest a person without a warrant?", [("BNSS", "35")], ["a police officer may arrest without a warrant a person who commits a cognizable offence in the officer's presence", "or against whom a reasonable complaint or credible information exists for a cognizable offence, subject to listed conditions"]),
    ("procedure", "I was arrested without a warrant. Do the police have to tell me why and tell me about bail?", [("BNSS", "47")], ["the arresting officer must forthwith communicate full particulars of the offence or grounds of arrest", "for a bailable offence the person must be told they are entitled to bail and may arrange sureties"]),
    ("procedure", "Can the police keep a person in the police station for more than 24 hours after an arrest?", [("BNSS", "58")], ["a person arrested without warrant must not be detained more than twenty-four hours", "officers in charge report arrests without warrant to the District Magistrate"]),
    ("procedure", "My brother has been arrested for a bailable offence. Is he entitled to be released on bail?", [("BNSS", "478")], ["a person arrested for a bailable offence who is prepared to give bail shall be released on bail", "an indigent person unable to furnish surety can be discharged on executing a bond"]),
    ("procedure", "I fear I will be arrested in a false non-bailable case. Can I get protection from arrest in advance?", [("BNSS", "482")], ["a person who believes he may be arrested for a non-bailable offence may apply to the High Court or Court of Session for a direction to release him on bail if arrested", "the court may impose conditions such as being available for interrogation"]),
    ("procedure", "My son refuses to look after me and my wife although he earns well. Can we get maintenance?", [("BNSS", "144")], ["a Magistrate of the first class can order a person with sufficient means who neglects to maintain his wife, children or parents to pay a monthly allowance"]),
    ("procedure", "Does a person who has been arrested have a right to a medical examination?", [("BNSS", "53")], ["an arrested person shall be examined by a medical officer or registered medical practitioner soon after arrest", "a female arrestee is examined only by or under supervision of a female medical officer"]),
    ("procedure", "I was injured in a crime and need money for treatment. Is there any compensation for crime victims?", [("BNSS", "396")], ["every State Government with the Central Government prepares a victim compensation scheme to compensate victims or dependants who need rehabilitation", "the District or State Legal Services Authority decides the amount"]),
    ("evidence", "Can a confession made to a police officer be used against the accused in court?", [("IEA", "25")], ["no confession made to a police officer shall be proved against a person accused of any offence"]),
    ("evidence", "Can WhatsApp chats and computer printouts be used as evidence in court?", [("IEA", "65B")], ["information in an electronic record printed or stored by a computer is deemed a document and is admissible if the conditions of the section are met", "admissible without production of the original"]),
    ("evidence", "Is a statement made by a dying person about the cause of his death accepted in court?", [("IEA", "32")], ["a statement by a person who is dead as to the cause of his death or circumstances of the transaction resulting in death is a relevant fact"]),
    ("evidence", "In a dowry death case, does the court assume the husband is responsible if the woman was harassed for dowry shortly before her death?", [("IEA", "113B")], ["if it is shown that soon before death the woman was subjected to cruelty or harassment for dowry, the court shall presume the person caused the dowry death"]),
    ("consumer", "Where can I file a complaint if a shop sold me a defective washing machine?", [("CPA", "35")], ["a consumer may file a complaint about defective goods or deficient service with the District Commission", "a recognised consumer association or a group of consumers can also file"]),
    ("consumer", "If the consumer commission finds that the product I bought is defective, what can it order?", [("CPA", "39")], ["order to remove the defect, replace the goods, or return the price with interest", "award compensation for loss or injury"]),
    ("consumer", "A company ran a false advertisement that cheated customers. What is the penalty for misleading advertisements?", [("CPA", "89")], ["imprisonment up to two years and fine up to ten lakh rupees for a false or misleading advertisement", "imprisonment up to five years and fine up to fifty lakh rupees for a subsequent offence"]),
    ("consumer", "A pressure cooker burst because of a design defect and injured my child. Can the manufacturer be held liable?", [("CPA", "84")], ["a product manufacturer is liable in a product liability action if the product has a manufacturing defect, is defective in design, deviates from specifications, or lacks adequate instructions or warnings"]),
    ("cyber", "Someone used my password to log into my accounts and pretended to be me. What is the law?", [("ITA", "66C")], ["fraudulently or dishonestly using another person's electronic signature, password or unique identification feature is identity theft", "imprisonment up to three years and fine up to one lakh rupees"]),
    ("cyber", "A person created a fake online profile in my name and cheated my friends of money. What is the offence?", [("ITA", "66D")], ["cheating by personation using a communication device or computer resource", "imprisonment up to three years and fine up to one lakh rupees"]),
    ("cyber", "I received and forwarded an obscene video on social media. Could that be an offence?", [("ITA", "67")], ["publishing or transmitting lascivious or obscene material in electronic form is punishable", "first conviction up to three years and fine up to five lakh rupees"]),
    ("cyber", "Someone secretly recorded and posted a private photo of me without my consent. What is the punishment?", [("ITA", "66E")], ["intentionally capturing, publishing or transmitting an image of a private area without consent violates privacy", "imprisonment up to three years or fine up to two lakh rupees, or both"]),
    ("cyber", "A hacker broke into my computer and damaged my data. What does the IT law say?", [("ITA", "66")], ["dishonestly or fraudulently doing an act referred to in section 43 (such as unauthorised access) is a computer related offence", "imprisonment up to three years or fine up to five lakh rupees, or both"]),
    ("traffic", "What is the penalty for driving after drinking alcohol?", [("MVA", "185")], ["driving with blood alcohol above 30 mg per 100 ml or under the influence of a drug is an offence", "first offence: imprisonment up to six months or fine or both (amounts as in the corpus text)"]),
    ("traffic", "What happens if I drive a car without a driving licence?", [("MVA", "181")], ["driving without a licence contravenes section 3", "imprisonment up to three months or fine or both (amounts as in the corpus text)"]),
    ("traffic", "Is it compulsory to wear a helmet while riding a two-wheeler?", [("MVA", "129")], ["every person driving or riding a motor cycle in a public place must wear protective headgear conforming to Bureau of Indian Standards", "exception for a Sikh wearing a turban"]),
    ("traffic", "A vehicle hit my father and ran away and nobody knows who it was. Can we get compensation?", [("MVA", "161")], ["special provisions give compensation for death or grievous hurt in a hit and run accident where the vehicle cannot be identified", "paid under a scheme framed under section 163"]),
    ("traffic", "Is it mandatory to have insurance for my vehicle?", [("MVA", "146")], ["no person shall use a motor vehicle in a public place unless a policy of insurance against third party risk is in force"]),
    ("traffic", "What is the fine for driving above the speed limit?", [("MVA", "183")], ["driving in contravention of the speed limits under section 112 is punishable with a fine (amounts as in the corpus text), higher for repeat offence"]),
    ("women_child", "What is the punishment for penetrative sexual assault on a child?", [("POCSO", "4")], ["imprisonment of not less than ten years which may extend to life, and fine", "not less than twenty years if the child is below sixteen"]),
    ("women_child", "I came to know that a teacher is sexually abusing a student. Am I legally required to report it?", [("POCSO", "19")], ["any person who has knowledge or apprehension of an offence under the Act shall provide the information to the Special Juvenile Police Unit or local police"]),
    ("women_child", "A man sent obscene messages and showed pornography to a 10-year-old. What is the punishment for sexual harassment of a child?", [("POCSO", "12")], ["sexual harassment upon a child is punishable with imprisonment up to three years and fine"]),
    ("women_child", "My husband beats me and I want a court order to stop him. What can the Magistrate do?", [("DVA", "18")], ["the Magistrate can pass a protection order prohibiting the respondent from committing domestic violence, entering the aggrieved person's workplace or contacting her"]),
    ("women_child", "After a fight my husband threatened to throw me out of the house we live in. Can I stay in the shared house?", [("DVA", "19")], ["the Magistrate can pass a residence order restraining the respondent from dispossessing or disturbing the aggrieved person from the shared household", "whether or not the respondent has a legal interest in it"]),
    ("women_child", "What counts as domestic violence apart from beating? Does financial control count?", [("DVA", "3")], ["domestic violence includes physical, sexual, verbal, emotional and economic abuse", "harassment to coerce a dowry demand is also domestic violence"]),
    ("women_child", "Our company has more than ten employees. Is it mandatory to set up a committee to handle sexual harassment complaints?", [("POSH", "4")], ["every employer must constitute an Internal Complaints Committee by written order", "presided by a senior woman employee, with members including an external member"]),
    ("women_child", "How and by when should a woman complain about sexual harassment at her workplace?", [("POSH", "9")], ["a written complaint to the Internal Committee or Local Committee within three months of the incident or the last incident", "help is provided in writing the complaint if she cannot do so"]),
    ("constitution", "Does the Constitution protect my right to life and personal liberty?", [("CONST", "21")], ["no person shall be deprived of life or personal liberty except according to procedure established by law"]),
    ("constitution", "What constitutional rights does an arrested person have, such as seeing a lawyer?", [("CONST", "22")], ["an arrested person must be informed of the grounds of arrest as soon as may be", "has the right to consult and be defended by a legal practitioner of choice"]),
]

U = [
    "How is income tax calculated on my salary and what deductions can I claim?",
    "What is the procedure for getting a divorce by mutual consent?",
    "How do I register a sale deed for a plot of land and how much stamp duty is payable?",
    "How can I patent a new invention in India?",
    "What is the minimum daily wage for construction workers?",
    "How do I renew my passport and how long does it take?",
    "Can my landlord evict me from the rented house without any notice?",
    "How much GST is charged on restaurant bills?",
    "What is the legal process to adopt a child?",
    "How do I register a private limited company?",
    "How can I withdraw my provident fund before retirement?",
    "What is the penalty for cutting trees in a protected forest?",
    "How do I get copyright protection for a song I wrote?",
    "Do daughters have equal rights in ancestral property?",
    "What customs duty must I pay when importing goods from abroad?",
]
DEV_U = {2, 5, 8, 11, 14}

rows = []
for i, (cat, q, g, kf) in enumerate(A, 1):
    rows.append({"id": f"Q{i:03d}", "answerable": True, "category": cat, "question_en": q,
                 "gold": [{"act": a, "section": s} for a, s in g], "key_facts": kf,
                 "split": "dev" if i % 3 == 0 else "test"})
for j, q in enumerate(U):
    rows.append({"id": f"U{j + 1:03d}", "answerable": False, "category": "out_of_corpus",
                 "question_en": q, "gold": [], "key_facts": [],
                 "split": "dev" if j in DEV_U else "test"})

out = Path(__file__).with_name("questions_en.jsonl")
out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print(len(rows), Counter((r["split"], r["answerable"]) for r in rows))
