# Case study

Each case is chosen by a fixed rule (see scripts/case_study.py), taking the shortest question that fits, so the examples are reproducible rather than hand-picked. Texts are shortened with "...".

## A. LoCoMo `conv-47-q127` (single-hop): the hybrid finds what BM25 misses

**Question:** Where does James get his ideas from?  
**Gold answer:** books, movies, dreams

**Evidence:**

- `D24:4` James: Thanks, John! I get them from various sources like books, movies, and even dreams.

**Top 5, BM25** (* = evidence):

1.   `D24:3` John: This game is called "Dungeons of the Dragon", very exciting! I'm really glad you're writing down what you need to do in a notebook. This will ...
2.   `D22:7` James: It was a bit challenging to get everything right, balancing mechanics and ensuring fairness. But with some trial and error, I managed to get ...
3.   `D17:18` James: They love it! They chase after it and run with it. It's a great way for them to get some exercise.
4.   `D6:6` James: Thanks, I'm glad you can feel the atmosphere. I got the idea from a walk with my dogs two weeks ago. We were walking around our neighborhood, ...
5.   `D30:17` James: Great idea! I hope it's easy to control.

**Top 5, hybrid (BM25 + MiniLM)** (* = evidence):

1. * `D24:4` James: Thanks, John! I get them from various sources like books, movies, and even dreams.
2.   `D24:3` John: This game is called "Dungeons of the Dragon", very exciting! I'm really glad you're writing down what you need to do in a notebook. This will ...
3.   `D7:16` James: Gotcha, what's the problem with the project? Need a hand figuring out some ideas?
4.   `D31:5` James: I can imagine how proud you must feel seeing your ideas come to life in a game. Has it been released for others to try yet?
5.   `D30:17` James: Great idea! I hope it's easy to control.

**Reader answers (token F1):** BM25 top 5: "A stranger." (0.00); hybrid top 5: "books, movies, and dreams." (1.00)

**What it shows:** 18 answerable single-evidence questions fit this rule. The evidence turn shares few words with the question, so BM25 ranks it low; MiniLM matches its meaning and the linear fusion lifts it into the top 5.

## B. LoCoMo `conv-49-q0` (multi-hop): an extracted fact answers what turns cannot

**Question:** What kind of car does Evan drive?  
**Gold answer:** Prius

**Evidence:**

- `D1:2` Evan: Hey Sam! Good to see you! Yeah, I just got back from a trip with my family in my new Prius.
- `D1:4` Evan: My old prius broke down, decided to get it repaired and sell it. Glad you asked, we went to Rockies, check it out. [shares image: a photo of a lake with rocks and mountains in the background]
- `D18:1` Evan: Hey Sam, good to hear from you. I've hit a bit of a snag - my new Prius, the one I just bought, broke down. It's a bit of a stressor since I rely on it for my active lifestyle and road trips. It's frustrating when ...
- `D18:3` Evan: You're telling me. I was really counting on this new Prius to be reliable. It's always a challenge when you have to deal with unexpected issues like this. But, I guess it's just one of those things - even new cars ...
- `D22:2` Evan: Hey Sam! That’s fantastic... nothing like a good hike to feel alive. We took the Prius for a long drive to the mountains last weekend. It was perfect until we got into a little scrape on the way back. [shares image: ...

**Top 5, turns (hybrid)** (* = evidence):

1.   `D9:16` Evan: It's only a two-hour drive from here, but trust me, it's worth every minute for the incredible views and peaceful atmosphere.
2.   `D8:24` Evan: Thanks! I love being in places like this - it brings back memories of road tripping in my trusty car. [shares image: a photography of a truck ...
3.   `D18:2` Sam: Hey Evan, that's rough. Dealing with a new car breaking down is such a hassle, especially when it's your main mode of transport.
4.   `D9:8` Evan: Yeah, thanks for the push, Sam. Oh, hey, I came across this pic when I was tidying up. I took a road trip last month - the scenery was stunning ...
5. * `D22:2` Evan: Hey Sam! That’s fantastic... nothing like a good hike to feel alive. We took the Prius for a long drive to the mountains last weekend. It was ...

**Top 5, mixed memory (hybrid)** (* = evidence):

1. * `F22:7` Evan recently went for a long drive to the mountains with friends in a Prius.
2.   `F10:2` Evan turns to painting or going for a drive to de-stress.
3.   `F17:8` Evan stays in shape by going to the gym and taking their car out for a spin.
4.   `D9:16` Evan: It's only a two-hour drive from here, but trust me, it's worth every minute for the incredible views and peaceful atmosphere.
5.   `F25:2` Sam enjoys going on car rides to chill and enjoy the view.

**Reader answers (token F1):** turns: "A truck." (0.00); mixed, same word budget: "A Prius." (1.00)

**What it shows:** 28 answerable questions fit this rule. A fact restates the evidence in one self-contained sentence with the person's name, so it ranks high and leaves room in the word budget for more evidence.

## C. LoCoMo `conv-30-q91` (adversarial): the profile signal boosts the wrong person

**Question:** How is Jon's store doing?  
**Gold answer:** The store is doing great.

**Evidence:**

- `D4:2` Gina: Hey Jon! The store's doing great! It's a wild ride. How's the biz?

**Top 5, turns (hybrid)** (* = evidence):

1.   `D4:1` Jon: Hey Gina! What's up? How's the store going? I gotta tell you about this thing with my biz.
2. * `D4:2` Gina: Hey Jon! The store's doing great! It's a wild ride. How's the biz?
3.   `D6:7` Jon: Congrats! That's awesome! What gave you the idea to start the online store?
4.   `D3:7` Jon: Your store looks great - your customers will be so comfy.
5.   `D2:1` Gina: Hey Jon! Long time no see! Things have been hectic lately. I just launched an ad campaign for my clothing store in hopes of growing the ...

**Top 5, turns (hybrid + profile signal)** (* = evidence):

1.   `D4:1` Jon: Hey Gina! What's up? How's the store going? I gotta tell you about this thing with my biz.
2.   `D6:7` Jon: Congrats! That's awesome! What gave you the idea to start the online store?
3.   `D3:7` Jon: Your store looks great - your customers will be so comfy.
4.   `D3:11` Jon: I'm always here to support you! Go create something awesome with your store. Keep it up!
5.   `D7:3` Jon: Thanks Gina! It's been tough, but I'm gonna make it happen. It's been great! And hey, you're awesome with your store. How's it going?

**What it shows:** 111 adversarial questions fit this rule. The question names one speaker, so the signal adds a bonus to that speaker's 185 turns, but the evidence was said by the other speaker and drops out of the top 5.

## D. LongMemEval `8e91e7d9` (multi-session): the hybrid misses the evidence

**Question:** What is the total number of siblings I have?  
**Gold answer:** 4

**Evidence:**

- `answer_477ae455_1#2` (2023/05/24 (Wed) 08:18) user: That's a lot of great resources, thanks! I'm particularly interested in the studies on how gender influences social network structure. I come from a family with 3 sisters, so I've always ...
- `answer_477ae455_2#0` (2023/05/25 (Thu) 00:16) user: I've been noticing some interesting trends in the demographics of the people I interact with, and I was wondering if you could help me find some data on the average gender ratio of book ...

**Top 5, BM25** (* = evidence):

1.   `sharegpt_8lpX5R7_19#8` (2023/05/29 (Mon) 04:53) assistant: I apologize for misunderstanding your request earlier. Here is the table showing the age-based demographics for ...
2.   `sharegpt_PZrBCF2_0#9` (2023/05/27 (Sat) 02:33) assistant: In this equation, the number of muffins (m) is the dependent variable because it is determined by the number of ...
3.   `sharegpt_8lpX5R7_19#7` (2023/05/29 (Mon) 04:53) user: This isn't what I'm asking for. Let me try again. I want the percentages of each demographic to be relative to the ...
4.   `ultrachat_147574#1` (2023/05/27 (Sat) 07:55) assistant: As an AI language model, it is not within my capacity to provide personal opinions, beliefs, or attitudes since I ...
5.   `sharegpt_PZrBCF2_0#8` (2023/05/27 (Sat) 02:33) user: Well, closer anyway. Victoria is baking muffins for her class. The number of muffins she makes is based on how many ...

**Top 5, hybrid** (* = evidence):

1.   `sharegpt_8lpX5R7_19#8` (2023/05/29 (Mon) 04:53) assistant: I apologize for misunderstanding your request earlier. Here is the table showing the age-based demographics for ...
2.   `sharegpt_8lpX5R7_19#4` (2023/05/29 (Mon) 04:53) assistant: Sure, here is a table showing the age-based demographics for the total, rural, and urban populations of China, ...
3.   `sharegpt_PZrBCF2_0#20` (2023/05/27 (Sat) 02:33) user: Half a number plus 5 is 11.What is the number?
4.   `sharegpt_8lpX5R7_19#6` (2023/05/29 (Mon) 04:53) assistant: Sure, here is the table showing the age-based demographics for the total, rural, and urban populations of China, ...
5.   `sharegpt_PZrBCF2_0#17` (2023/05/27 (Sat) 02:33) assistant: To write an expression that shows how many chocolate bars one of Amanda's friends will receive, we can use the ...

**Reader answers (token F1):** BM25: "I have 2 siblings." (0.00); Hybrid: "I have 2 siblings." (0.00); Oracle: "4" (1.00)

**What it shows:** 7 questions fit this rule. None of the evidence messages reaches the hybrid's top 10. The question uses different words from the evidence and a 50-session history holds many similar messages, so near misses fill the context; the oracle shows the reader could answer with the right message.

## E. LongMemEval `gpt4_b5700ca0` (temporal-reasoning): the hybrid answers where BM25 does not

**Question:** Where did I attend the religious activity last week?  
**Gold answer:** the Episcopal Church

**Evidence:**

- `answer_a17423e8_1#6` (2023/04/06 (Thu) 05:36) user: Yes, I'd like to take the next step. Please provide me with the contact information and application form. I'm looking forward to volunteering at the food bank and making a difference in my ...

**Top 5, BM25** (* = evidence):

1.   `answer_a17423e8_1#0` (2023/04/06 (Thu) 05:36) user: I'm looking for some information on local volunteer opportunities. I just helped out at an Easter Egg Hunt event last ...
2.   `534be93d_1#2` (2023/04/04 (Tue) 00:48) user: I have a few tasks I need to complete this week. On Wednesday, I need to send a report to my manager by 5 PM. On ...
3.   `109e07e8_2#2` (2023/03/14 (Tue) 18:53) user: I remember that after the meeting with Rachel on March 3rd, I didn't hear much about the promotion for a few weeks, ...
4.   `sharegpt_FpTfRvR_0#13` (2023/04/06 (Thu) 09:56) assistant: The Jewish population of Sokolów Malopolski around 1900 was significant, with Jews making up a substantial ...
5.   `109e07e8_2#11` (2023/03/14 (Tue) 18:53) assistant: Let's add that to the timeline: **March 3rd** * Meeting with Rachel (game-changer for your career) **March 4th - ...

**Top 5, hybrid** (* = evidence):

1.   `109e07e8_2#2` (2023/03/14 (Tue) 18:53) user: I remember that after the meeting with Rachel on March 3rd, I didn't hear much about the promotion for a few weeks, ...
2.   `answer_a17423e8_1#0` (2023/04/06 (Thu) 05:36) user: I'm looking for some information on local volunteer opportunities. I just helped out at an Easter Egg Hunt event last ...
3.   `534be93d_1#2` (2023/04/04 (Tue) 00:48) user: I have a few tasks I need to complete this week. On Wednesday, I need to send a report to my manager by 5 PM. On ...
4. * `answer_a17423e8_1#6` (2023/04/06 (Thu) 05:36) user: Yes, I'd like to take the next step. Please provide me with the contact information and application form. I'm looking ...
5.   `109e07e8_2#11` (2023/03/14 (Tue) 18:53) assistant: Let's add that to the timeline: **March 3rd** * Meeting with Rachel (game-changer for your career) **March 4th - ...

**Reader answers (token F1):** BM25: "Sokolów Malopolski." (0.00); Hybrid: "Episcopal Church." (1.00); Oracle: "Episcopal Church." (1.00)

**What it shows:** 2 questions fit this rule. BM25 ranks messages that repeat the question's common words; the dense half of the hybrid lifts the evidence message into the top 5, and the reader answers from it.
