"""
Builds research/eval/dataset/questions_ext.jsonl: the extended test set (revision 2).

46 further answerable lay-language questions, written after the original test set was
frozen and before any system was run on them, to widen coverage of the areas the original
set sampled thinly (constitutional rights, cyber, consumer, domestic violence, POSH, POCSO,
arrest procedure and non-penalty traffic rules), and 10 further out-of-corpus questions.
Gold sections were chosen by reading the parsed section text. Evidence questions and
Motor Vehicles Act penalty sections are deliberately excluded because the evaluated corpus
holds the repealed Evidence Act and a pre-2019 penalty text. All questions are test-only;
the abstention threshold is never calibrated on them. Not verified by a lawyer.
"""

import json
from collections import Counter
from pathlib import Path

A = [  # category, question, [(act, section)], key facts
    ("constitution", "People in my village do not allow us into the temple because of our caste and treat us as untouchable. Is this allowed?", [("CONST", "17")], ["untouchability is abolished and its practice in any form is forbidden", "enforcing any disability arising from untouchability is an offence"]),
    ("constitution", "Can the government stop me from criticising it in a newspaper article?", [("CONST", "19")], ["all citizens have the right to freedom of speech and expression", "the State may impose reasonable restrictions on listed grounds"]),
    ("constitution", "A contractor forces labourers to work without wages to repay an old debt. Does the Constitution allow this?", [("CONST", "23")], ["traffic in human beings, begar and other forced labour are prohibited", "contravention is an offence punishable by law"]),
    ("constitution", "A factory near my house employs 12-year-old children. Is that legal?", [("CONST", "24")], ["no child below fourteen years shall be employed in any factory, mine or hazardous employment"]),
    ("constitution", "If the government violates my fundamental rights, can I go directly to the Supreme Court?", [("CONST", "32")], ["the right to move the Supreme Court for enforcement of fundamental rights is guaranteed", "the Supreme Court can issue writs such as habeas corpus and mandamus"]),
    ("cyber", "An online shopping company disclosed my personal details to others in breach of our contract. What punishment applies?", [("ITA", "72A")], ["disclosing personal information obtained under a lawful contract without consent, with intent to cause wrongful loss or gain, is punishable", "imprisonment up to three years or fine up to five lakh rupees, or both"]),
    ("cyber", "Someone is spreading a sexually explicit video in WhatsApp groups. What is the punishment?", [("ITA", "67A")], ["publishing or transmitting material containing a sexually explicit act in electronic form is punishable", "first conviction: imprisonment up to five years and fine up to ten lakh rupees"]),
    ("cyber", "A person copied files from my laptop without my permission and installed a virus on it. Can I claim compensation?", [("ITA", "43")], ["accessing a computer or downloading data without permission, or introducing a computer virus, makes the person liable to pay compensation to the person affected"]),
    ("cyber", "Is a social media platform responsible for a defamatory post that one of its users uploaded?", [("ITA", "79")], ["an intermediary is not liable for third-party information it only hosts or transmits", "the exemption is lost if it does not remove the material after actual knowledge or government notice"]),
    ("consumer", "My laptop cost Rs 80,000 and the company refuses to repair a defect. Which consumer commission will hear a complaint of this value?", [("CPA", "34")], ["the District Commission entertains complaints where the value of goods or services paid does not exceed one crore rupees"]),
    ("consumer", "I bought a defective phone three years ago and only now want to complain. Is it too late to file a consumer complaint?", [("CPA", "69")], ["a complaint must be filed within two years from the date the cause of action arose", "a delay can be condoned if sufficient cause is shown and recorded"]),
    ("consumer", "A repair service did a bad job on my car and caused further damage. Can the service provider be held liable?", [("CPA", "85")], ["a product service provider is liable in a product liability action if the service was faulty, imperfect, deficient or inadequate"]),
    ("women_child", "After beating me, my husband stopped paying for household expenses and my medical bills. Can the court make him pay?", [("DVA", "20")], ["the Magistrate may direct the respondent to pay monetary relief for expenses and losses, including medical expenses and maintenance"]),
    ("women_child", "My in-laws are trying to force me out of my husband's family home. Do I have a right to live there?", [("DVA", "17")], ["every woman in a domestic relationship has the right to reside in the shared household, whether or not she has any title in it"]),
    ("women_child", "How do I apply to a Magistrate for help under the domestic violence law?", [("DVA", "12")], ["the aggrieved person, a Protection Officer or any other person on her behalf may present an application to the Magistrate seeking reliefs"]),
    ("women_child", "My husband keeps coming and threatening me even though the court passed a protection order. What happens to him?", [("DVA", "31")], ["breach of a protection order by the respondent is an offence", "imprisonment up to one year or fine up to twenty thousand rupees, or both"]),
    ("women_child", "Apart from a protection order, can I get compensation for the mental torture caused by my husband?", [("DVA", "22")], ["the Magistrate may order the respondent to pay compensation and damages for injuries including mental torture and emotional distress"]),
    ("women_child", "What does the committee at work do after a woman files a sexual harassment complaint?", [("POSH", "11")], ["the Internal or Local Committee makes an inquiry into the complaint in accordance with the service rules or prescribed manner"]),
    ("women_child", "What must an employer do to keep the workplace safe from sexual harassment?", [("POSH", "19")], ["the employer must provide a safe working environment", "display the consequences of sexual harassment and the order constituting the Internal Committee", "organise awareness workshops"]),
    ("women_child", "Someone used a child to make a pornographic video. What is the punishment?", [("POCSO", "14")], ["using a child for pornographic purposes is punishable with imprisonment of not less than five years and fine"]),
    ("women_child", "The school principal knew about a sexual offence against a student but did not report it to the police. Is that punishable?", [("POCSO", "21")], ["failing to report an offence under section 19 is punishable with imprisonment up to six months or fine or both", "a person in charge of an institution who fails to report a subordinate's offence faces up to one year and fine"]),
    ("women_child", "A parent falsely accused a neighbour of sexually assaulting their child to settle a personal grudge. Is a false complaint punishable?", [("POCSO", "22")], ["a false complaint made solely to humiliate, extort, threaten or defame is punishable with imprisonment up to six months or fine or both"]),
    ("procedure", "When the police arrest someone, do they have to prepare an arrest memo and tell the family?", [("BNSS", "36")], ["the arresting officer must bear clear identification of his name", "prepare a memorandum of arrest attested by a witness and countersigned by the arrested person", "inform the person that a relative or friend may be told of the arrest"]),
    ("procedure", "Can my brother meet his lawyer while the police are questioning him?", [("BNSS", "38")], ["an arrested person interrogated by the police is entitled to meet an advocate of his choice during interrogation, though not throughout"]),
    ("procedure", "Can the police arrest a woman at night?", [("BNSS", "43")], ["save in exceptional circumstances no woman shall be arrested after sunset and before sunrise", "in exceptional circumstances a woman police officer must obtain prior permission of the Judicial Magistrate"]),
    ("procedure", "The police say they need more time to investigate and want to keep my son in custody beyond 24 hours. What does the law allow?", [("BNSS", "187")], ["if the investigation cannot be completed within twenty-four hours the accused must be forwarded to the nearest Magistrate", "the Magistrate may authorise detention in custody for a limited period"]),
    ("procedure", "My cousin has been in jail as an undertrial for more than half of the maximum sentence for his offence. Can he be released?", [("BNSS", "479")], ["an undertrial who has been detained for up to one-half of the maximum imprisonment for the offence shall be released on bail", "the offence must not be punishable with death or life imprisonment"]),
    ("procedure", "The police called me to the station as a witness in a case. Do I have to answer their questions?", [("BNSS", "180")], ["a police officer investigating may examine orally any person supposed to be acquainted with the case", "the person must answer truly, except questions that would expose him to a criminal charge"]),
    ("procedure", "Can the police search my house without a warrant during an investigation?", [("BNSS", "185")], ["an officer in charge or investigating officer with reasonable grounds may search for a thing needed for the investigation", "the grounds must be recorded in writing and the search recorded by audio-video means"]),
    ("procedure", "The police want me to hand over my mobile phone as evidence. Can they demand it?", [("BNSS", "94")], ["a Court or officer in charge of a police station may by summons or written order require production of a document, electronic communication or communication device needed for an investigation"]),
    ("criminal", "My boyfriend had a physical relationship with me after promising to marry me, but he never meant to marry. Is that a crime?", [("BNS", "69")], ["sexual intercourse by deceitful means or a false promise to marry, not amounting to rape, is punishable", "imprisonment up to ten years and fine"]),
    ("criminal", "A group of men tried to tear off a woman's clothes in public. What is the punishment?", [("BNS", "76")], ["assaulting or using criminal force on a woman with intent to disrobe her is punishable", "imprisonment of not less than three years, up to seven years, and fine"]),
    ("criminal", "My landlord secretly put a camera in the bathroom of my rented room. What offence is that?", [("BNS", "77")], ["watching or capturing the image of a woman engaged in a private act where she expects not to be observed is voyeurism"]),
    ("criminal", "A man passed vulgar comments and made obscene gestures at a woman on a bus. What offence is this?", [("BNS", "79")], ["words, sounds, gestures or objects intended to insult the modesty of a woman are punishable", "simple imprisonment up to three years and fine"]),
    ("criminal", "My husband married another woman without divorcing me. Is that a crime?", [("BNS", "82")], ["marrying again while a husband or wife is living, where the marriage is void for that reason, is punishable", "imprisonment up to seven years and fine"]),
    ("criminal", "In a fight someone broke my arm. What is the punishment for causing grievous hurt?", [("BNS", "117")], ["voluntarily causing grievous hurt is punishable with imprisonment up to seven years and fine"]),
    ("criminal", "A thief broke into our house and stole jewellery. Is theft from a house punished more severely?", [("BNS", "305")], ["theft in a building used as a human dwelling or for custody of property is punishable with imprisonment up to seven years and fine"]),
    ("criminal", "A man came to my house pretending to be an electricity board officer and collected money from me. What offence is this?", [("BNS", "319")], ["cheating by pretending to be some other person is cheating by personation", "imprisonment up to five years, or fine, or both"]),
    ("criminal", "A group of drunk men keep singing obscene songs in a public park and annoying families. Is that an offence?", [("BNS", "296")], ["doing an obscene act or singing obscene songs in or near a public place to the annoyance of others is punishable", "imprisonment up to three months, or fine up to one thousand rupees, or both"]),
    ("criminal", "A bike rider rode recklessly on a crowded road and nearly hit children, but nobody was hurt. Is it an offence?", [("BNS", "281")], ["driving or riding on a public way so rashly or negligently as to endanger human life is punishable", "imprisonment up to six months, or fine up to one thousand rupees, or both"]),
    ("criminal", "A gang in our area keeps doing extortion and land grabbing. Which law deals with organised crime?", [("BNS", "111")], ["continuing unlawful activity such as extortion or land grabbing by a crime syndicate is organised crime"]),
    ("criminal", "A woman was raped by a group of men. What is the punishment for gang rape?", [("BNS", "70")], ["each person in a group that rapes a woman is deemed to have committed rape", "rigorous imprisonment of not less than twenty years, up to life, and fine"]),
    ("traffic", "My 16-year-old son wants to drive our car to school. Is he allowed to?", [("MVA", "4")], ["no person under eighteen years shall drive a motor vehicle in a public place", "a motor cycle up to 50cc may be driven after sixteen years"]),
    ("traffic", "I lent my car to a friend who has no driving licence. Am I responsible as the owner?", [("MVA", "5")], ["no owner shall cause or permit a person who does not satisfy sections 3 or 4 to drive the vehicle"]),
    ("traffic", "I was involved in an accident and someone was injured. What must I do as the driver?", [("MVA", "134")], ["the driver must take reasonable steps to secure medical attention for the injured person", "give information about the accident to the police as soon as possible"]),
    ("traffic", "Do I have to show my driving licence when a traffic policeman asks for it?", [("MVA", "130")], ["the driver must produce his licence for examination on demand by a police officer in uniform"]),
]

U = [
    "How do I apply for a new ration card for my family?",
    "How can I register a trademark for my clothing brand?",
    "What are the inheritance rules for property under Muslim personal law?",
    "How do I get my building plan approved by the municipal corporation?",
    "What is the procedure to change my name in official records?",
    "Which government loan schemes are available for small farmers?",
    "Do I need an FSSAI licence to start a home bakery business?",
    "How do I register a cooperative housing society?",
    "What documents do I need to get a work visa for Canada?",
    "How do I apply for a scholarship from the state government for college?",
]

rows = []
for i, (cat, q, g, kf) in enumerate(A, 1):
    rows.append({"id": f"X{i:03d}", "answerable": True, "category": cat, "question_en": q,
                 "gold": [{"act": a, "section": s} for a, s in g], "key_facts": kf, "split": "test"})
for j, q in enumerate(U, 1):
    rows.append({"id": f"XU{j:03d}", "answerable": False, "category": "out_of_corpus",
                 "question_en": q, "gold": [], "key_facts": [], "split": "test"})

out = Path(__file__).with_name("questions_ext.jsonl")
out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print(len(rows), Counter(r["category"] for r in rows))
