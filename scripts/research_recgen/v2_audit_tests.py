"""lens/explain.py-style tests for the v2 audit subset, written from each unit's explanation alone (before any test was
run): positives (should drive the unit), near misses (share surface features but lack the job), distant controls.
"""

T = {
    "a.L2.x56-": {  # forms of 'come', ' the' in technical prose
        "positives": ["Just then the old librarian came over and asked what we wanted.",
                      "Out came a tiny grey kitten from the box.",
                      "She heard a loud voice coming from the hallway.",
                      "Since we have defined the direction of the force, the integral is simple."],
        "near_misses": ["Just then the old librarian walked over and asked what we wanted.",
                        "Out jumped a tiny grey kitten from the box.",
                        "She heard a loud voice calling from the hallway.",
                        "We went to the park and played with a ball."],
        "distant": ["def add(a, b):\n    return a + b", "1, 2, 3, 4, 5, 6, 7, 8, 9"]},
    "a.L6.x30+": {  # the digit 0 (leading zero, index)
        "positives": ["The probability is 0.25 in this case.", "x = values[0] + values[1]",
                      "The loss was reduced to 0.05 dB.", "print(\"{0} likes {1}\".format(a, b))"],
        "near_misses": ["The probability is 1.25 in this case.", "x = values[1] + values[2]",
                        "The loss was reduced to 5 dB.", "print(\"{1} likes {2}\".format(a, b))"],
        "distant": ["The cat slept on the warm windowsill all afternoon.", "Once upon a time there was a princess."]},
    "b.L2.u3+": {  # copula ' is' after a subject, assignment ' ='
        "positives": ["Paris is the capital of France.", "The mitochondrion is an organelle found in cells.",
                      "Lithium fluoride is the only alkali halide that is poorly soluble.", "total = 0\ncount = len(items)"],
        "near_misses": ["Paris was the capital of France.", "The mitochondria are organelles found in cells.",
                        "Is lithium fluoride soluble in water?", "if total == 0 and count > 1:"],
        "distant": ["Ha ha ha, wow!", "The quick brown fox jumps over the lazy dog."]},
    "b.L6.u9+": {  # digits/commas inside numbers and dates; proper names
        "positives": ["Gandhi was born on October 2, 1869, in Porbandar.", "The city has 291,247 residents.",
                      "\"Well,\" said Grant, \"we could try.\"", "His friends Harpalus, Nearchus and Ptolemy followed."],
        "near_misses": ["Gandhi was born in the autumn in a coastal town.", "The city has many residents.",
                        "\"Well,\" he said, \"we could try.\"", "His friends and his brother followed."],
        "distant": ["for i in range(10):\n    pass", "Mix the flour and the sugar in a bowl."]},
    "d.L2.f547+": {  # ' just'
        "positives": ["I just wanted to say thank you.", "It is just a number, nothing more.",
                      "The ball was just before the line.", "We just couldn't understand it."],
        "near_misses": ["I only wanted to say thank you.", "It is merely a number, nothing more.",
                        "The ball was right before the line.", "We simply couldn't understand it."],
        "distant": ["x = np.zeros((3, 3))", "Photosynthesis converts light into chemical energy."]},
    "d.L6.f314+": {  # verbs of making: create, design, build, craft
        "positives": ["Our goal is to create a safe space for students.", "They decided to build a small wooden boat.",
                      "She spent the summer designing a new logo.", "Congress created the Army Nurse Corps."],
        "near_misses": ["Our goal is to find a safe space for students.", "They decided to buy a small wooden boat.",
                        "She spent the summer reviewing a new logo.", "Congress abolished the Army Nurse Corps."],
        "distant": ["3.14159 2.71828 1.41421", "The river flows north into the sea."]},
    "e.L2.u227-": {  # copula ' is' after a subject noun phrase
        "positives": ["The moral of the story is to always be kind.", "A function is just a type of relation.",
                      "Direct response marketing is a powerful tool.", "The most important thing in life is love."],
        "near_misses": ["The moral of the story was to always be kind.", "A function maps inputs to outputs.",
                        "Direct response marketing became a powerful tool.", "The most important things in life are free."],
        "distant": ["import os\nimport sys", "Red, green, blue, yellow."]},
    "e.L2.u428+": {  # ' of' in 'X of Y' names, assignment ' =' in code
        "positives": ["The Army of Northern Virginia surrendered in 1865.", "The day of judgment is near.",
                      "output = True", "Ticks survive by feeding on the blood of mammals."],
        "near_misses": ["The Confederate army surrendered in 1865.", "Judgment day is near.",
                        "if output: print(output)", "Ticks survive by feeding on mammals."],
        "distant": ["She smiled and waved goodbye.", "Seven plus five equals twelve."]},
    "c.L2.h5": {  # second word of 'in X' phrases
        "positives": ["In fact, she would be very angry.", "We left early in order to catch the train.",
                      "In addition, regular exercise helps.", "Express y in terms of x."],
        "near_misses": ["Indeed, she would be very angry.", "We left early so that we could catch the train.",
                        "Also, regular exercise helps.", "Express y using x."],
        "distant": ["while True:\n    break", "Blue whales are the largest animals."]},
    "c.L10.h5": {  # inside a quotation, reading the opening quote
        "positives": ["'Nothing is decided yet,' said Stella quickly.", "The ‘wild West’ was a dangerous place.",
                      "'What did you say, my lamb?' asked Mrs. Morrison.", "He called it ‘New Age’ music."],
        "near_misses": ["Nothing is decided yet, said Stella quickly.", "The wild West was a dangerous place.",
                        "What did you say, my lamb? asked Mrs. Morrison.", "He called it New Age music."],
        "distant": ["x = [1, 2, 3]", "The temperature fell below zero overnight."]},
}
