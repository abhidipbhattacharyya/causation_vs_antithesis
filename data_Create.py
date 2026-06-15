import json

sentence_pairs = [
    {"so": "She trained for months, so she was able to finish the marathon.",
     "yet": "She trained for months, yet she was unable to finish the marathon."},

    {"so": "He saved every paycheck, so he was able to buy the car outright.",
     "yet": "He saved every paycheck, yet he was unable to buy the car outright."},

    {"so": "They rehearsed for hours, so they were able to remember every line.",
     "yet": "They rehearsed for hours, yet they were unable to remember every line."},

    {"so": "I explained the topic clearly, so they were able to understand it.",
     "yet": "I explained the topic clearly, yet they were unable to understand it."},

    {"so": "We followed the instructions, so we were able to assemble the table.",
     "yet": "We followed the instructions, yet we were unable to assemble the table."},

    {"so": "She booked the tickets early, so she was able to get front-row seats.",
     "yet": "She booked the tickets early, yet she was unable to get front-row seats."},

    {"so": "He asked for help politely, so they were able to assist him quickly.",
     "yet": "He asked for help politely, yet they were unable to assist him quickly."},

    {"so": "We left the house on time, so we were able to catch the last bus.",
     "yet": "We left the house on time, yet we were unable to catch the last bus."},

    {"so": "I practiced every evening, so I was able to play the solo well.",
     "yet": "I practiced every evening, yet I was unable to play the solo well."},

    {"so": "The mechanic fixed the engine, so we were able to drive to Denver.",
     "yet": "The mechanic fixed the engine, yet we were unable to drive to Denver."},

    {"so": "He brought his ID today, so he was able to enter the building.",
     "yet": "He brought his ID today, yet he was unable to enter the building."},

    {"so": "They paid the fee on time, so they were able to register early.",
     "yet": "They paid the fee on time, yet they were unable to register early."},

    {"so": "She followed all the rules, so she was able to join the contest.",
     "yet": "She followed all the rules, yet she was unable to join the contest."},

    {"so": "I wore the right shoes, so I was able to hike the steep trail.",
     "yet": "I wore the right shoes, yet I was unable to hike the steep trail."},

    {"so": "The phone was fully charged, so I was able to use it all day.",
     "yet": "The phone was fully charged, yet I was unable to use it all day."},

    {"so": "He read the manual twice, so he was able to fix the printer.",
     "yet": "He read the manual twice, yet he was unable to fix the printer."},

    {"so": "They cleaned the driveway fast, so they were able to leave early.",
     "yet": "They cleaned the driveway fast, yet they were unable to leave early."},

    {"so": "She finished her project early, so she was able to relax all day.",
     "yet": "She finished her project early, yet she was unable to relax all day."},

    {"so": "We submitted the forms yesterday, so we were able to get approval.",
     "yet": "We submitted the forms yesterday, yet we were unable to get approval."},

    {"so": "The lion escaped its cage, so zookeepers were able to recapture it quickly.",
     "yet": "The lion escaped its cage, yet zookeepers were unable to recapture it quickly."},

    {"so": "The magician spoke the words, so the spell was able to reverse the curse.",
     "yet": "The magician spoke the words, yet the spell was unable to reverse the curse."},

    {"so": "The pilot checked all systems, so she was able to land the plane safely.",
     "yet": "The pilot checked all systems, yet she was unable to land the plane safely."},

    {"so": "The robot detected the threat, so it was able to avoid the explosion.",
     "yet": "The robot detected the threat, yet it was unable to avoid the explosion."},

    {"so": "The cat climbed the curtains, so it was able to reach the top shelf.",
     "yet": "The cat climbed the curtains, yet it was unable to reach the top shelf."},

    {"so": "The knight trained for years, so he was able to defeat the dragon.",
     "yet": "The knight trained for years, yet he was unable to defeat the dragon."},

    {"so": "The chef followed directions, so he was able to perfect the recipe.",
     "yet": "The chef followed directions, yet he was unable to perfect the recipe."},

    {"so": "The astronauts ran drills daily, so they were able to handle the crisis.",
     "yet": "The astronauts ran drills daily, yet they were unable to handle the crisis."},

    {"so": "The dog smelled the trail, so it was able to find the missing hiker.",
     "yet": "The dog smelled the trail, yet it was unable to find the missing hiker."},

    {"so": "The hacker used a flaw, so she was able to bypass the firewall.",
     "yet": "The hacker used a flaw, yet she was unable to bypass the firewall."}
]

# Save to JSON
with open("sentence_pairs.json", "w") as f:
    json.dump(sentence_pairs, f, indent=4)

print("JSON file created successfully.")
