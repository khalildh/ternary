"""facts_big: a larger factual-recall probe (bench/tasks.py writes it to data/tasks/facts_big.jsonl), about 850
4-way multiple-choice items of general world knowledge, the facts a web / Wikipedia corpus states often: capitals
(beyond the 53 of capitals.jsonl), countries' continents, languages and currencies, chemical elements and symbols,
astronomy, authors, artworks, inventors and discoverers, famous people's professions and birthplaces, animal classes,
basic science and units, dates of well-known events, geography.

Each item is {"context", "choices", "gold", "category"}: modelbench reads the first three (the generic format) and
ignores "category", which is for per-category accuracies. Distractors come from the same category (other capitals,
other symbols, other years near the right one) unless an item lists its own; the gold position is balanced within
each category (equal counts of 0..3 up to one), all from fixed seeds. Only stable facts: no heads of state,
populations, or anything that changed recently (currencies of countries that joined the euro lately, renamed
capitals, ...). Items whose distractor could also be right (a second official language, a co-discoverer) exclude it.
"""

import random

# ---------------------------------------------------------------- capitals beyond the 53 of capitals.jsonl

CAPITALS = [
    # Europe
    ("Albania", "Tirana"), ("Andorra", "Andorra la Vella"), ("Belarus", "Minsk"),
    ("Bosnia and Herzegovina", "Sarajevo"), ("Bulgaria", "Sofia"), ("Croatia", "Zagreb"), ("Cyprus", "Nicosia"),
    ("Estonia", "Tallinn"), ("Iceland", "Reykjavik"), ("Latvia", "Riga"), ("Lithuania", "Vilnius"),
    ("Malta", "Valletta"), ("Moldova", "Chisinau"), ("Montenegro", "Podgorica"), ("North Macedonia", "Skopje"),
    ("Serbia", "Belgrade"), ("Slovakia", "Bratislava"), ("Slovenia", "Ljubljana"), ("Liechtenstein", "Vaduz"),
    ("Georgia", "Tbilisi"), ("Armenia", "Yerevan"), ("Azerbaijan", "Baku"),
    # Asia
    ("Afghanistan", "Kabul"), ("Bangladesh", "Dhaka"), ("Bhutan", "Thimphu"), ("Cambodia", "Phnom Penh"),
    ("Laos", "Vientiane"), ("Malaysia", "Kuala Lumpur"), ("Mongolia", "Ulaanbaatar"), ("Myanmar", "Naypyidaw"),
    ("Nepal", "Kathmandu"), ("North Korea", "Pyongyang"), ("Uzbekistan", "Tashkent"), ("Kyrgyzstan", "Bishkek"),
    ("Tajikistan", "Dushanbe"), ("Turkmenistan", "Ashgabat"), ("Syria", "Damascus"), ("Lebanon", "Beirut"),
    ("Kuwait", "Kuwait City"), ("Qatar", "Doha"), ("Bahrain", "Manama"), ("the United Arab Emirates", "Abu Dhabi"),
    ("Oman", "Muscat"), ("Brunei", "Bandar Seri Begawan"), ("East Timor", "Dili"), ("the Maldives", "Malé"),
    # Africa
    ("Algeria", "Algiers"), ("Tunisia", "Tunis"), ("Libya", "Tripoli"),
    ("South Sudan", "Juba"), ("Ghana", "Accra"), ("Senegal", "Dakar"), ("Mali", "Bamako"), ("Niger", "Niamey"),
    ("Chad", "N'Djamena"), ("Cameroon", "Yaoundé"), ("Gabon", "Libreville"),
    ("the Republic of the Congo", "Brazzaville"), ("the Democratic Republic of the Congo", "Kinshasa"),
    ("Angola", "Luanda"), ("Zambia", "Lusaka"), ("Zimbabwe", "Harare"), ("Mozambique", "Maputo"),
    ("Madagascar", "Antananarivo"), ("Uganda", "Kampala"), ("Rwanda", "Kigali"), ("Somalia", "Mogadishu"),
    ("Eritrea", "Asmara"), ("Botswana", "Gaborone"), ("Namibia", "Windhoek"), ("Malawi", "Lilongwe"),
    ("Liberia", "Monrovia"), ("Sierra Leone", "Freetown"), ("Guinea", "Conakry"), ("Burkina Faso", "Ouagadougou"),
    ("Togo", "Lomé"), ("Mauritania", "Nouakchott"), ("Lesotho", "Maseru"), ("the Gambia", "Banjul"),
    ("the Central African Republic", "Bangui"), ("Mauritius", "Port Louis"), ("Cape Verde", "Praia"),
    ("Guinea-Bissau", "Bissau"),
    # the Americas
    ("Ecuador", "Quito"), ("Venezuela", "Caracas"), ("Uruguay", "Montevideo"), ("Paraguay", "Asunción"),
    ("Guyana", "Georgetown"), ("Suriname", "Paramaribo"), ("Panama", "Panama City"), ("Costa Rica", "San José"),
    ("Nicaragua", "Managua"), ("Honduras", "Tegucigalpa"), ("El Salvador", "San Salvador"),
    ("Guatemala", "Guatemala City"), ("Belize", "Belmopan"), ("Jamaica", "Kingston"), ("Haiti", "Port-au-Prince"),
    ("the Dominican Republic", "Santo Domingo"), ("the Bahamas", "Nassau"), ("Trinidad and Tobago", "Port of Spain"),
    ("Barbados", "Bridgetown"),
    # Oceania
    ("Fiji", "Suva"), ("Papua New Guinea", "Port Moresby"), ("Samoa", "Apia"), ("Tonga", "Nuku'alofa"),
]

# ---------------------------------------------------------------- countries: continent, language, currency

CONTINENTS = {
    "Europe": ["France", "Germany", "Poland", "Sweden", "Norway", "Italy", "Spain", "Portugal", "Hungary", "Austria",
               "Ireland", "Greece", "Finland", "Belgium"],
    "Asia": ["Japan", "China", "India", "Thailand", "Vietnam", "Mongolia", "Nepal", "Bangladesh", "Pakistan",
             "Saudi Arabia", "Iran", "Malaysia", "South Korea", "Cambodia", "Laos"],
    "Africa": ["Kenya", "Nigeria", "Ghana", "Ethiopia", "Senegal", "Angola", "Tanzania", "Uganda", "Zambia",
               "Zimbabwe", "Mali", "Botswana", "Namibia", "Cameroon", "Madagascar"],
    "South America": ["Brazil", "Argentina", "Chile", "Peru", "Colombia", "Venezuela", "Uruguay", "Paraguay",
                      "Bolivia", "Ecuador"],
    "North America": ["Canada", "the United States", "Mexico", "Cuba", "Guatemala", "Honduras", "Costa Rica",
                      "Jamaica"],
}

# (country, official language, languages of the pool that also have official or regional status there)
LANGUAGES = [
    ("Brazil", "Portuguese", []), ("Portugal", "Portuguese", []), ("Spain", "Spanish", []),
    ("Mexico", "Spanish", []), ("Argentina", "Spanish", []), ("Colombia", "Spanish", []), ("Chile", "Spanish", []),
    ("Cuba", "Spanish", []), ("France", "French", []), ("Germany", "German", ["Danish"]),
    ("Austria", "German", ["Hungarian"]), ("Italy", "Italian", ["German", "French"]),
    ("the Netherlands", "Dutch", []), ("Russia", "Russian", []), ("Japan", "Japanese", []),
    ("South Korea", "Korean", []), ("China", "Chinese", []), ("Saudi Arabia", "Arabic", []), ("Egypt", "Arabic", []),
    ("Iraq", "Arabic", []), ("Jordan", "Arabic", []), ("Greece", "Greek", []), ("Turkey", "Turkish", []),
    ("Poland", "Polish", ["German"]), ("Sweden", "Swedish", []), ("Norway", "Norwegian", []),
    ("Denmark", "Danish", ["German"]), ("Hungary", "Hungarian", ["German"]), ("the Czech Republic", "Czech", ["Polish", "German"]),
    ("Romania", "Romanian", ["Hungarian", "German", "Ukrainian"]), ("Iran", "Persian", []), ("Thailand", "Thai", []), ("Vietnam", "Vietnamese", []),
    ("Indonesia", "Indonesian", []), ("Ukraine", "Ukrainian", ["Russian", "Hungarian", "Romanian"]), ("Bulgaria", "Bulgarian", ["Turkish"]),
    ("Iceland", "Icelandic", []),
]
LANGUAGE_POOL_EXTRA = ["English", "Hindi"]

CURRENCIES = [
    ("the United Kingdom", "pound"), ("the United States", "dollar"), ("China", "yuan"), ("India", "rupee"),
    ("Russia", "ruble"), ("Mexico", "peso"), ("Brazil", "real"), ("South Korea", "won"), ("Switzerland", "franc"),
    ("Sweden", "krona"), ("Norway", "krone"), ("Denmark", "krone"), ("Turkey", "lira"), ("Poland", "zloty"),
    ("Israel", "shekel"), ("South Africa", "rand"), ("Thailand", "baht"), ("Vietnam", "dong"),
    ("Indonesia", "rupiah"), ("Saudi Arabia", "riyal"), ("Egypt", "pound"), ("Hungary", "forint"),
    ("the Czech Republic", "koruna"), ("the Philippines", "peso"), ("Argentina", "peso"), ("Malaysia", "ringgit"),
    ("Nigeria", "naira"), ("Kenya", "shilling"), ("Ukraine", "hryvnia"), ("Pakistan", "rupee"),
    ("Bangladesh", "taka"), ("Australia", "dollar"), ("Canada", "dollar"), ("Germany", "euro"), ("France", "euro"),
    ("Italy", "euro"), ("Spain", "euro"), ("Ireland", "euro"), ("Greece", "euro"), ("Romania", "leu"),
    ("Peru", "sol"), ("Chile", "peso"), ("Colombia", "peso"), ("Qatar", "riyal"), ("Morocco", "dirham"),
    ("the United Arab Emirates", "dirham"), ("Ghana", "cedi"), ("Ethiopia", "birr"), 
    ("Laos", "kip"), ("Armenia", "dram"), ("Kazakhstan", "tenge"),
]

# ---------------------------------------------------------------- chemical elements

ELEMENTS = [
    ("hydrogen", "H"), ("helium", "He"), ("lithium", "Li"), ("beryllium", "Be"), ("boron", "B"), ("carbon", "C"),
    ("nitrogen", "N"), ("oxygen", "O"), ("fluorine", "F"), ("neon", "Ne"), ("sodium", "Na"), ("magnesium", "Mg"),
    ("aluminium", "Al"), ("silicon", "Si"), ("phosphorus", "P"), ("sulfur", "S"), ("chlorine", "Cl"),
    ("argon", "Ar"), ("potassium", "K"), ("calcium", "Ca"), ("titanium", "Ti"), ("chromium", "Cr"),
    ("manganese", "Mn"), ("iron", "Fe"), ("cobalt", "Co"), ("nickel", "Ni"), ("copper", "Cu"), ("zinc", "Zn"),
    ("arsenic", "As"), ("bromine", "Br"), ("krypton", "Kr"), ("silver", "Ag"), ("tin", "Sn"), ("iodine", "I"),
    ("xenon", "Xe"), ("tungsten", "W"), ("platinum", "Pt"), ("gold", "Au"), ("mercury", "Hg"), ("lead", "Pb"),
    ("uranium", "U"), ("radium", "Ra"), ("radon", "Rn"), ("plutonium", "Pu"),
]
# symbol -> element for these (not the ones spelled two ways, aluminium / sulfur)
ELEMENTS_REVERSE = ["H", "He", "C", "N", "O", "Na", "K", "Ca", "Fe", "Cu", "Zn", "Ag", "Sn", "Au", "Hg", "Pb", "U",
                    "Ne", "Cl", "Mg", "Si", "P", "Ni", "I", "W", "Pt", "Li", "Ar", "Co", "Ti"]

# ---------------------------------------------------------------- astronomy (own distractors)

PLANETS = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]

ASTRONOMY = [
    ("The Red Planet is", " Mars", [" Venus", " Jupiter", " Neptune"]),
    ("The planet best known for its large, bright rings is", " Saturn", [" Mars", " Mercury", " Venus"]),
    ("The hottest planet in the solar system is", " Venus", [" Mars", " Neptune", " Uranus"]),
    ("The smallest planet in the solar system is", " Mercury", [" Jupiter", " Saturn", " Neptune"]),
    ("The planet that rotates on its side, with its axis tilted almost 98 degrees, is", " Uranus",
     [" Mercury", " Mars", " Jupiter"]),
    ("The Great Red Spot is a giant storm on", " Jupiter", [" Mercury", " Venus", " Uranus"]),
    ("Olympus Mons, the tallest volcano in the solar system, is on", " Mars", [" Earth", " Venus", " Mercury"]),
    ("Phobos and Deimos are the two moons of", " Mars", [" Jupiter", " Saturn", " Neptune"]),
    ("Titan is the largest moon of", " Saturn", [" Mars", " Uranus", " Mercury"]),
    ("The largest moon in the solar system is", " Ganymede", [" Phobos", " Deimos", " Charon"]),
    ("The asteroid belt lies between the orbits of Mars and", " Jupiter", [" Venus", " Mercury", " Earth"]),
    ("The Kuiper belt lies beyond the orbit of", " Neptune", [" Mercury", " Venus", " Mars"]),
    ("The star at the center of the solar system is the", " Sun", [" Moon", " North Star", " Sirius"]),
    ("Earth's only natural satellite is the", " Moon", [" Sun", " Phobos", " Titan"]),
    ("The solar system has", " eight planets", [" five planets", " twelve planets", " three planets"]),
    ("In 2006, Pluto was reclassified as a", " dwarf planet", [" comet", " star", " galaxy"]),
    ("The galaxy that contains the solar system is the", " Milky Way", [" Andromeda Galaxy", " Triangulum Galaxy",
                                                                       " Whirlpool Galaxy"]),
    ("The first person to walk on the Moon was", " Neil Armstrong", [" Yuri Gagarin", " John Glenn",
                                                                    " Alan Shepard"]),
    ("The first human to travel into space was", " Yuri Gagarin", [" Neil Armstrong", " Buzz Aldrin",
                                                                  " John Glenn"]),
    ("The first artificial satellite, launched by the Soviet Union in 1957, was", " Sputnik 1",
     [" Apollo 11", " Voyager 1", " Hubble"]),
    ("The space telescope launched in 1990 and named after an American astronomer is the", " Hubble Space Telescope",
     [" Kepler Space Telescope", " Spitzer Space Telescope", " Chandra X-ray Observatory"]),
    ("The Apollo mission that first landed humans on the Moon was", " Apollo 11", [" Apollo 1", " Apollo 7",
                                                                                  " Apollo 17"]),
    ("A light-year is a unit of", " distance", [" time", " speed", " mass"]),
    ("The Sun is a", " star", [" planet", " moon", " comet"]),
    ("The force that keeps the planets in orbit around the Sun is", " gravity", [" magnetism", " friction",
                                                                                " electricity"]),
    ("A solar eclipse happens when the Moon passes between the Earth and the", " Sun", [" Mars", " Jupiter",
                                                                                       " Venus"]),
    ("The brightest star in the night sky is", " Sirius", [" Polaris", " Betelgeuse", " Vega"]),
    ("The North Star is also called", " Polaris", [" Sirius", " Vega", " Rigel"]),
    ("The constellation known as the Hunter is", " Orion", [" Cassiopeia", " Ursa Major", " Leo"]),
    ("The Earth turns once on its axis in about", " 24 hours", [" one week", " one hour", " one year"]),
    ("The Moon goes around the Earth in about", " one month", [" one day", " one year", " one hour"]),
    ("Halley's Comet returns to the inner solar system about every", " 76 years", [" 7 years", " 760 years",
                                                                                  " 7,600 years"]),
    ("Light from the Sun reaches the Earth in about", " eight minutes", [" eight seconds", " eight hours",
                                                                        " eight days"]),
    ("Io, Europa and Callisto are moons of", " Jupiter", [" Venus", " Mercury", " Mars"]),
    ("The large galaxy nearest to the Milky Way is the", " Andromeda Galaxy", [" Sombrero Galaxy",
                                                                              " Whirlpool Galaxy",
                                                                              " Pinwheel Galaxy"]),
    ("Saturn's moon Enceladus and Jupiter's moon Europa are thought to have oceans of liquid water under their",
     " ice", [" sand", " lava", " clouds"]),
    ("The dwarf planet Pluto's largest moon is", " Charon", [" Titan", " Io", " Phobos"]),
    ("The layer of gas surrounding the Earth is called the", " atmosphere", [" mantle", " crust", " core"]),
    ("Stars are mostly made of hydrogen and", " helium", [" iron", " carbon", " gold"]),
    ("A star that explodes at the end of its life is called a", " supernova", [" comet", " meteor", " nebula"]),
    ("A region of space whose gravity is so strong that not even light can escape is a", " black hole",
     [" white dwarf", " comet", " nebula"]),
    ("A rock from space that reaches the Earth's surface is called a", " meteorite", [" comet", " planet", " star"]),
]
# the planet in the n-th place from the Sun
for _i, _p in enumerate(PLANETS):
    ASTRONOMY.append((f"The {ORDINALS[_i]} planet from the Sun is", " " + _p,
                      None))   # distractors: other planets (filled in below)

# ---------------------------------------------------------------- authors and artworks

BOOKS = [
    ("Romeo and Juliet", "William Shakespeare"), ("Macbeth", "William Shakespeare"),
    ("War and Peace", "Leo Tolstoy"), ("Anna Karenina", "Leo Tolstoy"), ("Crime and Punishment", "Fyodor Dostoevsky"),
    ("The Brothers Karamazov", "Fyodor Dostoevsky"), ("Don Quixote", "Miguel de Cervantes"),
    ("The Divine Comedy", "Dante Alighieri"), ("The Odyssey", "Homer"), ("The Iliad", "Homer"),
    ("Moby-Dick", "Herman Melville"), ("The Adventures of Tom Sawyer", "Mark Twain"),
    ("Adventures of Huckleberry Finn", "Mark Twain"), ("Oliver Twist", "Charles Dickens"),
    ("A Tale of Two Cities", "Charles Dickens"), ("Great Expectations", "Charles Dickens"),
    ("Nineteen Eighty-Four", "George Orwell"), ("Animal Farm", "George Orwell"), ("Brave New World", "Aldous Huxley"),
    ("The Great Gatsby", "F. Scott Fitzgerald"), ("To Kill a Mockingbird", "Harper Lee"),
    ("The Old Man and the Sea", "Ernest Hemingway"), ("Frankenstein", "Mary Shelley"), ("Dracula", "Bram Stoker"),
    ("Jane Eyre", "Charlotte Brontë"), ("Wuthering Heights", "Emily Brontë"), ("Les Misérables", "Victor Hugo"),
    ("The Hunchback of Notre-Dame", "Victor Hugo"), ("The Three Musketeers", "Alexandre Dumas"),
    ("The Count of Monte Cristo", "Alexandre Dumas"), ("Madame Bovary", "Gustave Flaubert"),
    ("Faust", "Johann Wolfgang von Goethe"), ("The Metamorphosis", "Franz Kafka"),
    ("One Hundred Years of Solitude", "Gabriel García Márquez"), ("The Lord of the Rings", "J. R. R. Tolkien"),
    ("The Hobbit", "J. R. R. Tolkien"), ("The Chronicles of Narnia", "C. S. Lewis"),
    ("Alice's Adventures in Wonderland", "Lewis Carroll"), ("The Catcher in the Rye", "J. D. Salinger"),
    ("Of Mice and Men", "John Steinbeck"), ("The Grapes of Wrath", "John Steinbeck"),
    ("Treasure Island", "Robert Louis Stevenson"), ("The Picture of Dorian Gray", "Oscar Wilde"),
    ("The Time Machine", "H. G. Wells"), ("The War of the Worlds", "H. G. Wells"),
    ("Twenty Thousand Leagues Under the Seas", "Jules Verne"), ("Around the World in Eighty Days", "Jules Verne"),
    ("Robinson Crusoe", "Daniel Defoe"), ("Gulliver's Travels", "Jonathan Swift"),
    ("The Canterbury Tales", "Geoffrey Chaucer"), ("Paradise Lost", "John Milton"),
    ("The Prince", "Niccolò Machiavelli"), ("The Republic", "Plato"), ("Das Kapital", "Karl Marx"),
    ("The Wealth of Nations", "Adam Smith"), ("The Little Prince", "Antoine de Saint-Exupéry"),
    ("The Raven", "Edgar Allan Poe"), ("Leaves of Grass", "Walt Whitman"), ("Emma", "Jane Austen"),
    ("Sense and Sensibility", "Jane Austen"), ("Little Women", "Louisa May Alcott"),
    ("Uncle Tom's Cabin", "Harriet Beecher Stowe"), ("The Jungle Book", "Rudyard Kipling"),
    ("Lolita", "Vladimir Nabokov"), ("Doctor Zhivago", "Boris Pasternak"),
    ("The Adventures of Pinocchio", "Carlo Collodi"), ("The Tale of Peter Rabbit", "Beatrix Potter"),
    ("The Cat in the Hat", "Dr. Seuss"), ("Charlie and the Chocolate Factory", "Roald Dahl"),
    ("Murder on the Orient Express", "Agatha Christie"), ("A Brief History of Time", "Stephen Hawking"),
    ("The Art of War", "Sun Tzu"), ("Fahrenheit 451", "Ray Bradbury"), ("The Shining", "Stephen King"),
    ("The Handmaid's Tale", "Margaret Atwood"), ("Things Fall Apart", "Chinua Achebe"),
]
BOOK_CONTEXTS = {"The Raven": "The poem The Raven was written by", "Leaves of Grass":
                 "The poetry collection Leaves of Grass was written by", "Emma": "The novel Emma was written by",
                 "The Republic": "The philosophical dialogue The Republic was written by",
                 "Faust": "The play Faust was written by", "The Prince": "The political treatise The Prince was written by"}
EXTRA_AUTHOR_ITEMS = [
    ("The Harry Potter books were written by", "J. K. Rowling"),
    ("The Sherlock Holmes stories were written by", "Arthur Conan Doyle"),
]

PAINTINGS = [
    ("the Mona Lisa", "Leonardo da Vinci"), ("The Starry Night", "Vincent van Gogh"), ("Guernica", "Pablo Picasso"),
    ("The Last Supper", "Leonardo da Vinci"), ("The Persistence of Memory", "Salvador Dalí"),
    ("The Birth of Venus", "Sandro Botticelli"), ("The Night Watch", "Rembrandt"), ("The Scream", "Edvard Munch"),
    ("Girl with a Pearl Earring", "Johannes Vermeer"), ("the Water Lilies series", "Claude Monet"),
    ("the ceiling of the Sistine Chapel", "Michelangelo"), ("The School of Athens", "Raphael"),
    ("American Gothic", "Grant Wood"), ("Campbell's Soup Cans", "Andy Warhol"),
]
MUSIC = [
    ("the Moonlight Sonata", "Ludwig van Beethoven"), ("the opera The Magic Flute", "Wolfgang Amadeus Mozart"),
    ("The Four Seasons", "Antonio Vivaldi"), ("the ballet Swan Lake", "Pyotr Ilyich Tchaikovsky"),
    ("the ballet The Nutcracker", "Pyotr Ilyich Tchaikovsky"), ("the oratorio Messiah", "George Frideric Handel"),
    ("the Brandenburg Concertos", "Johann Sebastian Bach"), ("the opera cycle The Ring of the Nibelung",
                                                             "Richard Wagner"),
    ("the waltz The Blue Danube", "Johann Strauss II"), ("Boléro", "Maurice Ravel"),
    ("the opera Carmen", "Georges Bizet"), ("the opera La traviata", "Giuseppe Verdi"),
    ("the opera Madama Butterfly", "Giacomo Puccini"), ("the orchestral suite The Planets", "Gustav Holst"),
    ("Clair de lune", "Claude Debussy"), ("the Ninth Symphony with the Ode to Joy", "Ludwig van Beethoven"),
]

# ---------------------------------------------------------------- inventors and discoverers

# (context, person, people of the pool who would also be right)
INVENTORS = [
    ("The telephone was invented by", "Alexander Graham Bell", []),
    ("The phonograph was invented by", "Thomas Edison", []),
    ("Penicillin was discovered by", "Alexander Fleming", []),
    ("The World Wide Web was invented by", "Tim Berners-Lee", []),
    ("The printing press with movable metal type was introduced to Europe by", "Johannes Gutenberg", []),
    ("Radium and polonium were discovered by", "Marie Curie", []),
    ("The laws of motion and of universal gravitation were formulated by", "Isaac Newton", []),
    ("The periodic table of the elements was created by", "Dmitri Mendeleev", []),
    ("The first vaccine against smallpox was developed by", "Edward Jenner", []),
    ("Pasteurization is named after", "Louis Pasteur", []),
    ("The heliocentric model of the solar system was revived in the sixteenth century by", "Nicolaus Copernicus",
     []),
    ("The four largest moons of Jupiter were discovered in 1610 by", "Galileo Galilei", []),
    ("Dynamite was invented by", "Alfred Nobel", []),
    ("The laws of heredity in pea plants were discovered by", "Gregor Mendel", []),
    ("The planet Uranus was discovered by", "William Herschel", []),
    ("The electron was discovered by", "J. J. Thomson", []),
    ("The atomic nucleus was discovered by", "Ernest Rutherford", []),
    ("The first polio vaccine was developed by", "Jonas Salk", []),
    ("The Celsius temperature scale is named after", "Anders Celsius", []),
    ("X-rays were discovered by", "Wilhelm Röntgen", []),
    ("Radioactivity was discovered in 1896 by", "Henri Becquerel", ["Marie Curie"]),
    ("The cotton gin was invented by", "Eli Whitney", []),
    ("Morse code is named after", "Samuel Morse", []),
    ("The diesel engine was invented by", "Rudolf Diesel", []),
    ("The uncertainty principle was formulated by", "Werner Heisenberg", []),
    ("The equations of classical electromagnetism are named after", "James Clerk Maxwell", []),
    ("The principle of buoyancy is named after", "Archimedes", []),
    ("Calculus was developed independently by Isaac Newton and", "Gottfried Wilhelm Leibniz", ["Isaac Newton"]),
    ("Logarithms were introduced in 1614 by", "John Napier", []),
    ("The Analytical Engine, an early design for a mechanical computer, was designed by", "Charles Babbage", []),
    ("The Turing machine was described by", "Alan Turing", []),
    ("Bacteria were first seen under a microscope by", "Antonie van Leeuwenhoek", []),
    ("The laws of planetary motion were formulated by", "Johannes Kepler", []),
    ("The lightning rod was invented by", "Benjamin Franklin", []),
    ("The safety elevator was invented by", "Elisha Otis", []),
    ("The first powered airplane flight, in 1903, was made by", "the Wright brothers", []),
    ("The mercury thermometer was invented by", "Daniel Gabriel Fahrenheit", []),
    ("Electromagnetic induction was discovered in 1831 by", "Michael Faraday", []),
    ("The first electric battery, the voltaic pile, was invented by", "Alessandro Volta", []),
    ("The Pythagorean theorem is named after", "Pythagoras", []),
    ("The double-helix structure of DNA was described in 1953 by", "James Watson and Francis Crick", []),
    ("The first vaccine against rabies was developed by", "Louis Pasteur", []),
    ("The number e is called Euler's number after", "Leonhard Euler", []),
    ("Planck's constant is named after", "Max Planck", []),
    ("The Kelvin temperature scale is named after", "Lord Kelvin", []),
    ("Halley's Comet is named after", "Edmond Halley", []),
    ("The first expedition to reach the South Pole, in 1911, was led by", "Roald Amundsen", []),
    ("The first voyage by sea from Europe to India around Africa was led by", "Vasco da Gama", []),
    ("The theory of general relativity was published in 1915 by", "Albert Einstein", []),
    ("The method of classifying living things with two-part Latin names was developed by", "Carl Linnaeus", []),
]

# ---------------------------------------------------------------- famous people

PROFESSIONS = [
    ("Wolfgang Amadeus Mozart", "composer"), ("Ludwig van Beethoven", "composer"),
    ("Johann Sebastian Bach", "composer"), ("Frédéric Chopin", "composer"), ("Pyotr Ilyich Tchaikovsky", "composer"),
    ("Antonio Vivaldi", "composer"), ("George Frideric Handel", "composer"), ("Johannes Brahms", "composer"),
    ("Franz Schubert", "composer"), ("Joseph Haydn", "composer"),
    ("Vincent van Gogh", "painter"), ("Claude Monet", "painter"), ("Rembrandt", "painter"),
    ("Frida Kahlo", "painter"), ("Salvador Dalí", "painter"), ("Sandro Botticelli", "painter"),
    ("Johannes Vermeer", "painter"), ("Paul Cézanne", "painter"), ("Edvard Munch", "painter"),
    ("Christopher Columbus", "explorer"), ("Ferdinand Magellan", "explorer"), ("Vasco da Gama", "explorer"),
    ("Roald Amundsen", "explorer"), ("Marco Polo", "explorer"), ("Ernest Shackleton", "explorer"),
    ("Socrates", "philosopher"), ("Plato", "philosopher"), ("Confucius", "philosopher"),
    ("Immanuel Kant", "philosopher"), ("Friedrich Nietzsche", "philosopher"), ("Baruch Spinoza", "philosopher"),
    ("Neil Armstrong", "astronaut"), ("Buzz Aldrin", "astronaut"), ("John Glenn", "astronaut"),
    ("Albert Einstein", "physicist"), ("Niels Bohr", "physicist"), ("Max Planck", "physicist"),
    ("Richard Feynman", "physicist"), ("Werner Heisenberg", "physicist"), ("Erwin Schrödinger", "physicist"),
    ("Leo Tolstoy", "novelist"), ("Charles Dickens", "novelist"), ("Jane Austen", "novelist"),
    ("Fyodor Dostoevsky", "novelist"), ("Ernest Hemingway", "novelist"),
]

BIRTHPLACES = [
    ("Ludwig van Beethoven", "Germany", []), ("Wolfgang Amadeus Mozart", "Austria", ["Germany"]),
    ("Johann Sebastian Bach", "Germany", []), ("Frédéric Chopin", "Poland", []),
    ("Pyotr Ilyich Tchaikovsky", "Russia", []), ("Antonio Vivaldi", "Italy", []),
    ("Vincent van Gogh", "the Netherlands", []), ("Rembrandt", "the Netherlands", []),
    ("Pablo Picasso", "Spain", []), ("Salvador Dalí", "Spain", []), ("Claude Monet", "France", []),
    ("Frida Kahlo", "Mexico", []), ("William Shakespeare", "England", []), ("Charles Dickens", "England", []),
    ("Leo Tolstoy", "Russia", []), ("Miguel de Cervantes", "Spain", []), ("Victor Hugo", "France", []),
    ("Hans Christian Andersen", "Denmark", []), ("Henrik Ibsen", "Norway", []),
    ("Gabriel García Márquez", "Colombia", []), ("Pablo Neruda", "Chile", []), ("Jorge Luis Borges", "Argentina", []),
    ("Mark Twain", "the United States", []), ("Albert Einstein", "Germany", []), ("Isaac Newton", "England", []),
    ("Galileo Galilei", "Italy", []), ("Nicolaus Copernicus", "Poland", ["Germany"]), ("Alfred Nobel", "Sweden", []),
    ("Mahatma Gandhi", "India", []), ("Confucius", "China", []), ("Socrates", "Greece", []),
    ("Aristotle", "Greece", []), ("Nelson Mandela", "South Africa", []), ("Ferdinand Magellan", "Portugal", []),
    ("Roald Amundsen", "Norway", []), ("Akira Kurosawa", "Japan", []), ("Jean Sibelius", "Finland", ["Russia"]),
    ("Abraham Lincoln", "the United States", []), ("Pelé", "Brazil", []), ("Leonardo da Vinci", "Italy", []),
    ("Dante Alighieri", "Italy", []), ("Katsushika Hokusai", "Japan", []),
]

# ---------------------------------------------------------------- animals: class (plural, so no a / an)

ANIMALS = {
    "mammals": ["Whales", "Dolphins", "Bats", "Kangaroos", "Elephants", "Horses", "Platypuses", "Seals", "Wolves",
                "Rabbits", "Camels"],
    "birds": ["Penguins", "Ostriches", "Eagles", "Owls", "Parrots", "Flamingos", "Emus", "Crows", "Pigeons",
              "Swans"],
    "reptiles": ["Crocodiles", "Snakes", "Lizards", "Turtles", "Tortoises", "Alligators", "Iguanas", "Chameleons",
                 "Geckos", "Komodo dragons"],
    "amphibians": ["Frogs", "Toads", "Salamanders", "Newts", "Axolotls"],
    "fish": ["Sharks", "Salmon", "Tuna", "Trout", "Goldfish", "Seahorses", "Eels", "Clownfish", "Cod"],
    "insects": ["Ants", "Bees", "Butterflies", "Beetles", "Mosquitoes", "Grasshoppers", "Dragonflies", "Ladybugs",
                "Termites", "Moths"],
}

# ---------------------------------------------------------------- basic science and units (own distractors)

SCIENCE = [
    ("The SI unit of force is the", " newton", [" joule", " watt", " pascal"]),
    ("The SI unit of energy is the", " joule", [" newton", " volt", " pascal"]),
    ("The SI unit of power is the", " watt", [" joule", " newton", " ohm"]),
    ("The SI unit of pressure is the", " pascal", [" watt", " joule", " ampere"]),
    ("The SI unit of electric current is the", " ampere", [" volt", " ohm", " watt"]),
    ("The unit of electric potential difference is the", " volt", [" ampere", " ohm", " newton"]),
    ("The unit of electrical resistance is the", " ohm", [" volt", " watt", " joule"]),
    ("The SI unit of frequency is the", " hertz", [" pascal", " newton", " kelvin"]),
    ("The SI base unit of mass is the", " kilogram", [" meter", " second", " ampere"]),
    ("The SI base unit of length is the", " meter", [" kilogram", " second", " kelvin"]),
    ("The SI base unit of time is the", " second", [" meter", " kilogram", " mole"]),
    ("The SI base unit of temperature is the", " kelvin", [" meter", " candela", " ampere"]),
    ("The SI unit of electric charge is the", " coulomb", [" tesla", " pascal", " hertz"]),
    ("There are 1,000 grams in a", " kilogram", [" pound", " ton", " ounce"]),
    ("There are 100 centimeters in a", " meter", [" kilometer", " mile", " foot"]),
    ("There are 1,000 meters in a", " kilometer", [" centimeter", " millimeter", " foot"]),
    ("There are 60 seconds in a", " minute", [" day", " week", " year"]),
    ("A leap year has", " 366 days", [" 365 days", " 364 days", " 360 days"]),
    ("A dozen is", " twelve", [" ten", " twenty", " six"]),
    ("A century is a period of", " 100 years", [" 10 years", " 1,000 years", " 50 years"]),
    ("The chemical formula of carbon dioxide is", " CO2", [" H2O", " NaCl", " O2"]),
    ("The chemical formula of table salt is", " NaCl", [" CO2", " H2O", " CH4"]),
    ("The pH of pure water at 25 degrees Celsius is", " 7", [" 1", " 14", " 3"]),
    ("The speed of light in a vacuum is about 300,000 kilometers per", " second", [" hour", " day", " year"]),
    ("The powerhouse of the cell is the", " mitochondria", [" nucleus", " cell wall", " ribosome"]),
    ("DNA stands for", " deoxyribonucleic acid", [" dinitrogen acid", " dual nucleic acid", " dextrose acid"]),
    ("The center of an atom is called the", " nucleus", [" electron", " shell", " orbit"]),
    ("The negatively charged particle in an atom is the", " electron", [" proton", " neutron", " nucleus"]),
    ("The positively charged particle in the nucleus of an atom is the", " proton", [" electron", " neutron",
                                                                                   " photon"]),
    ("The particle with no electric charge in the nucleus of an atom is the", " neutron", [" proton", " electron",
                                                                                         " ion"]),
    ("The most abundant gas in the Earth's atmosphere is", " nitrogen", [" oxygen", " carbon dioxide", " argon"]),
    ("A water molecule is made of hydrogen and", " oxygen", [" carbon", " nitrogen", " helium"]),
    ("The hardest natural material is", " diamond", [" gold", " iron", " glass"]),
    ("Diamond and graphite are both made of", " carbon", [" silicon", " iron", " sodium"]),
    ("Sound cannot travel through a", " vacuum", [" liquid", " solid", " gas"]),
    ("The adult human skeleton has", " 206 bones", [" 106 bones", " 306 bones", " 56 bones"]),
    ("The largest organ of the human body is the", " skin", [" liver", " heart", " brain"]),
    ("Red blood cells carry", " oxygen", [" sugar", " nitrogen", " helium"]),
    ("The study of living things is called", " biology", [" geology", " astronomy", " physics"]),
    ("The study of rocks and the structure of the Earth is called", " geology", [" biology", " astronomy",
                                                                                " botany"]),
    ("The study of stars, planets and galaxies is called", " astronomy", [" geology", " botany", " zoology"]),
    ("The study of plants is called", " botany", [" zoology", " geology", " astronomy"]),
    ("At sea level, water boils at 212 degrees", " Fahrenheit", [" Celsius", " Kelvin", " Rankine"]),
    ("At sea level, water freezes at 32 degrees", " Fahrenheit", [" Celsius", " Kelvin", " Rankine"]),
    ("Normal human body temperature is about 37 degrees", " Celsius", [" Fahrenheit", " Kelvin", " Rankine"]),
    ("A right angle measures", " 90 degrees", [" 45 degrees", " 180 degrees", " 60 degrees"]),
    ("The angles of a triangle add up to", " 180 degrees", [" 90 degrees", " 360 degrees", " 270 degrees"]),
    ("A full circle has", " 360 degrees", [" 180 degrees", " 90 degrees", " 100 degrees"]),
    ("The number pi is approximately", " 3.14", [" 2.71", " 1.41", " 1.62"]),
    ("The square root of 144 is", " 12", [" 14", " 72", " 24"]),
    ("A hexagon has", " six sides", [" five sides", " eight sides", " seven sides"]),
    ("An octagon has", " eight sides", [" six sides", " ten sides", " seven sides"]),
    ("A pentagon has", " five sides", [" six sides", " four sides", " eight sides"]),
    ("Newton's first law of motion is also called the law of", " inertia", [" gravity", " friction",
                                                                           " buoyancy"]),
    ("The change of water vapor into liquid water is called", " condensation", [" evaporation", " melting",
                                                                               " freezing"]),
    ("The change of liquid water into water vapor is called", " evaporation", [" condensation", " freezing",
                                                                              " melting"]),
    ("Plants take up water through their", " roots", [" flowers", " seeds", " petals"]),
    ("The green pigment in plants that absorbs light is", " chlorophyll", [" hemoglobin", " keratin",
                                                                          " melanin"]),
    ("A barometer measures", " air pressure", [" temperature", " humidity", " wind speed"]),
    ("The Richter scale measures the strength of", " earthquakes", [" hurricanes", " tornadoes", " floods"]),
    ("Rust forms when iron reacts with water and", " oxygen", [" nitrogen", " helium", " neon"]),
    ("A normal human body cell has", " 23 pairs of chromosomes", [" 13 pairs of chromosomes",
                                                             " 33 pairs of chromosomes",
                                                             " 46 pairs of chromosomes"]),
    ("The basic unit of life is the", " cell", [" atom", " organ", " tissue"]),
    ("Insulin is made by the", " pancreas", [" liver", " lungs", " kidneys"]),
    ("The organs that filter the blood and make urine are the", " kidneys", [" lungs", " heart", " stomach"]),
    ("The bones that protect the brain form the", " skull", [" spine", " ribcage", " pelvis"]),
    ("The organs that take in oxygen when we breathe are the", " lungs", [" kidneys", " liver", " stomach"]),
    ("The process by which living things produce offspring is called", " reproduction", [" respiration",
                                                                                        " digestion",
                                                                                        " evaporation"]),
    ("Electric current flows easily through metals because they are good", " conductors", [" insulators",
                                                                                           " magnets",
                                                                                           " lenses"]),
    ("Ice floats on water because ice is less dense than", " liquid water", [" air", " steam", " wood"]),
]

# ---------------------------------------------------------------- dates (distractors: other years nearby)

DATES = [
    ("Christopher Columbus first reached the Americas in", 1492),
    ("The United States Declaration of Independence was adopted in", 1776),
    ("The French Revolution began in", 1789), ("World War I began in", 1914), ("World War I ended in", 1918),
    ("World War II began in", 1939), ("World War II ended in", 1945), ("The Berlin Wall fell in", 1989),
    ("The Berlin Wall was built in", 1961), ("The first humans landed on the Moon in", 1969),
    ("The Titanic sank in", 1912), ("The Battle of Hastings was fought in", 1066), ("Magna Carta was sealed in", 1215),
    ("The Russian Revolution took place in", 1917), ("The Soviet Union was dissolved in", 1991),
    ("The September 11 attacks on the United States took place in", 2001),
    ("The American Civil War began in", 1861), ("The American Civil War ended in", 1865),
    ("Abraham Lincoln was assassinated in", 1865), ("India gained independence from Britain in", 1947),
    ("The Great Fire of London took place in", 1666), ("The Wall Street Crash took place in", 1929),
    ("The atomic bomb was dropped on Hiroshima in", 1945), ("Martin Luther published his Ninety-five Theses in", 1517),
    ("Constantinople fell to the Ottoman Turks in", 1453), ("Napoleon was defeated at the Battle of Waterloo in", 1815),
    ("The Wright brothers made the first powered airplane flight in", 1903),
    ("The Soviet Union launched Sputnik 1, the first artificial satellite, in", 1957),
    ("Yuri Gagarin became the first human in space in", 1961), ("Nelson Mandela was released from prison in", 1990),
    ("The United Nations was founded in", 1945), ("The People's Republic of China was founded in", 1949),
    ("The Chernobyl nuclear disaster happened in", 1986), ("The Treaty of Versailles was signed in", 1919),
    ("The United States Constitution was signed in", 1787), ("The Spanish Armada was defeated in", 1588),
    ("Japan attacked Pearl Harbor in", 1941), ("The D-Day landings in Normandy took place in", 1944),
    ("The Cuban Missile Crisis took place in", 1962), ("John F. Kennedy was assassinated in", 1963),
    ("Martin Luther King Jr. gave his \"I Have a Dream\" speech in", 1963), ("Germany was reunified in", 1990),
    ("The Suez Canal opened in", 1869), ("The Eiffel Tower was completed in", 1889),
    ("Charles Darwin published On the Origin of Species in", 1859), ("The first iPhone was released in", 2007),
    ("The Boston Tea Party took place in", 1773), ("Mahatma Gandhi was assassinated in", 1948),
    ("The State of Israel was established in", 1948), ("The Korean War began in", 1950),
    ("Charlemagne was crowned emperor in the year", 800), ("The first FIFA World Cup was held in", 1930),
    ("The first modern Olympic Games were held in Athens in", 1896), ("The Panama Canal opened in", 1914),
    ("Elizabeth II became Queen of the United Kingdom in", 1952), ("Queen Elizabeth II died in", 2022),
    ("The Fukushima nuclear disaster happened in", 2011),
    ("The Indian Ocean earthquake and tsunami happened in", 2004), ("Hurricane Katrina struck New Orleans in", 2005),
    ("The Great Chicago Fire took place in", 1871), ("Barack Obama was first elected President of the United States in",
                                                     2008),
    ("Euro banknotes and coins were introduced in", 2002), ("The Battle of Gettysburg was fought in", 1863),
    ("The Western Roman Empire is traditionally said to have fallen in", 476),
    ("The Mayflower arrived in North America in", 1620), ("The Battle of Trafalgar was fought in", 1805),
    ("The Rwandan genocide took place in", 1994), ("The World Health Organization declared COVID-19 a pandemic in", 2020),
    ("The Space Shuttle Challenger broke apart shortly after launch in", 1986),
]

# ---------------------------------------------------------------- geography (own distractors)

GEOGRAPHY = [
    ("The largest country in the world by area is", " Russia", [" Canada", " China", " Brazil"]),
    ("The second-largest country in the world by area is", " Canada", [" Brazil", " Australia", " India"]),
    ("The smallest country in the world by area is", " Vatican City", [" Monaco", " Malta", " Luxembourg"]),
    ("The largest continent by area is", " Asia", [" Africa", " Europe", " South America"]),
    ("The smallest continent by area is", " Australia", [" Europe", " Antarctica", " South America"]),
    ("The largest island in the world is", " Greenland", [" Madagascar", " Iceland", " Sicily"]),
    ("The largest hot desert in the world is the", " Sahara", [" Gobi", " Kalahari", " Atacama"]),
    ("The longest river in South America is the", " Amazon", [" Orinoco", " Paraná", " Magdalena"]),
    ("The longest river in Europe is the", " Volga", [" Thames", " Seine", " Tiber"]),
    ("The longest river in Asia is the", " Yangtze", [" Thames", " Danube", " Rhine"]),
    ("The longest river in the United Kingdom is the", " Severn", [" Thames", " Trent", " Mersey"]),
    ("The deepest point in the world's oceans is in the", " Mariana Trench", [" English Channel", " Red Sea",
                                                                             " Baltic Sea"]),
    ("The highest waterfall in the world is", " Angel Falls", [" Niagara Falls", " Victoria Falls",
                                                              " Iguazu Falls"]),
    ("The largest lake in Africa is", " Lake Victoria", [" Lake Geneva", " Lake Como", " Lake Titicaca"]),
    ("The deepest lake in the world is", " Lake Baikal", [" Lake Geneva", " Lake Erie", " Lake Como"]),
    ("The largest inland body of water in the world is the", " Caspian Sea", [" Dead Sea", " Lake Geneva",
                                                                            " Lake Erie"]),
    ("The highest mountain in Africa is", " Mount Kilimanjaro", [" Mont Blanc", " Mount Fuji", " Ben Nevis"]),
    ("The highest mountain in South America is", " Aconcagua", [" Mont Blanc", " Mount Fuji", " Kilimanjaro"]),
    ("The highest mountain in North America is", " Denali", [" Mont Blanc", " Mount Fuji", " Ben Nevis"]),
    ("The highest mountain in Japan is", " Mount Fuji", [" Mount Everest", " Mont Blanc", " Kilimanjaro"]),
    ("The longest mountain range on land is the", " Andes", [" Alps", " Pyrenees", " Urals"]),
    ("Mount Everest is in the", " Himalayas", [" Alps", " Andes", " Rocky Mountains"]),
    ("The Matterhorn is a mountain in the", " Alps", [" Andes", " Himalayas", " Rocky Mountains"]),
    ("Most of the Amazon rainforest is in", " Brazil", [" Argentina", " Chile", " Mexico"]),
    ("The Great Barrier Reef lies off the coast of", " Australia", [" Brazil", " Canada", " Norway"]),
    ("The Grand Canyon is in the American state of", " Arizona", [" Florida", " Maine", " Ohio"]),
    ("The largest state of the United States by area is", " Alaska", [" Texas", " California", " Montana"]),
    ("The largest country in South America by area is", " Brazil", [" Argentina", " Peru", " Colombia"]),
    ("The largest country in Africa by area is", " Algeria", [" Kenya", " Nigeria", " Egypt"]),
    ("The Panama Canal connects the Atlantic Ocean and the", " Pacific Ocean", [" Indian Ocean", " Arctic Ocean",
                                                                              " Southern Ocean"]),
    ("The Strait of Gibraltar separates Spain from", " Morocco", [" Italy", " Egypt", " France"]),
    ("The English Channel separates England from", " France", [" Ireland", " Norway", " Spain"]),
    ("The Nile flows into the", " Mediterranean Sea", [" Red Sea", " Atlantic Ocean", " Indian Ocean"]),
    ("The Danube flows into the", " Black Sea", [" North Sea", " Baltic Sea", " Atlantic Ocean"]),
    ("The Amazon River flows into the", " Atlantic Ocean", [" Pacific Ocean", " Indian Ocean", " Arctic Ocean"]),
    ("The River Thames flows through", " London", [" Paris", " Rome", " Berlin"]),
    ("The Seine flows through", " Paris", [" London", " Rome", " Madrid"]),
    ("The Tiber flows through", " Rome", [" Paris", " London", " Vienna"]),
    ("The lowest point on land is the shore of the", " Dead Sea", [" Caspian Sea", " Black Sea", " Red Sea"]),
    ("Mount Everest lies on the border between Nepal and", " China", [" India", " Pakistan", " Bhutan"]),
    ("The Atacama Desert is in", " Chile", [" Egypt", " Mongolia", " Australia"]),
    ("The Gobi Desert lies in China and", " Mongolia", [" India", " Iran", " Egypt"]),
    ("Iceland is an island in the", " Atlantic Ocean", [" Pacific Ocean", " Indian Ocean", " Mediterranean Sea"]),
    ("Madagascar is an island in the", " Indian Ocean", [" Atlantic Ocean", " Pacific Ocean", " Arctic Ocean"]),
    ("The Hawaiian Islands are in the", " Pacific Ocean", [" Atlantic Ocean", " Indian Ocean", " Arctic Ocean"]),
    ("The Rocky Mountains are in", " North America", [" Africa", " Europe", " Australia"]),
    ("The Ural Mountains are traditionally the boundary between Europe and", " Asia", [" Africa", " South America",
                                                                                     " Australia"]),
    ("The South Pole is on the continent of", " Antarctica", [" Australia", " Africa", " South America"]),
    ("The smallest of the world's five oceans is the", " Arctic Ocean", [" Pacific Ocean", " Atlantic Ocean",
                                                                         " Indian Ocean"]),
    ("The second-largest ocean on Earth is the", " Atlantic Ocean", [" Arctic Ocean", " Southern Ocean",
                                                                     " Indian Ocean"]),
    ("The Great Wall is in", " China", [" India", " Egypt", " Peru"]),
    ("Victoria Falls is on the", " Zambezi River", [" Nile", " Amazon River", " Danube"]),
    ("Niagara Falls lies on the border between the United States and", " Canada", [" Mexico", " Cuba",
                                                                                  " Brazil"]),
    ("The Sahara Desert is in", " Africa", [" Asia", " South America", " Australia"]),
    ("Machu Picchu is in", " Peru", [" Mexico", " Brazil", " Chile"]),
    ("The pyramids of Giza are in", " Egypt", [" Mexico", " Peru", " India"]),
    ("The Taj Mahal is in", " India", [" Pakistan", " Iran", " Egypt"]),
    ("The Colosseum is in", " Rome", [" Athens", " Paris", " Madrid"]),
    ("The Statue of Liberty is in", " New York", [" Chicago", " Boston", " Los Angeles"]),
    ("The Acropolis is in", " Athens", [" Rome", " Istanbul", " Cairo"]),
    ("The Equator divides the Earth into the Northern and the", " Southern Hemisphere", [" Eastern Hemisphere",
                                                                                         " Western Hemisphere",
                                                                                         " Upper Hemisphere"]),
    ("The imaginary line at 0 degrees longitude is the", " Prime Meridian", [" Equator", " Tropic of Cancer",
                                                                            " Arctic Circle"]),
]


# ---------------------------------------------------------------- the items

def _pool_rows(rng, pairs, template, exclude=None):
    """(context, right, wrongs) for each (subject, answer) of pairs: three distractors from the other answers."""
    answers = list(dict.fromkeys(a for _, a in pairs))
    rows = []
    for i, (subj, ans) in enumerate(pairs):
        bad = {ans, *((exclude or {}).get(i, []))}
        wrong = rng.sample([a for a in answers if a not in bad], 3)
        rows.append((template(subj), " " + ans, [" " + w for w in wrong]))
    return rows


def _balanced(rng, category, rows):
    """Items with the gold position balanced: counts of 0..3 equal up to one, in a shuffled order."""
    pos = [i % 4 for i in range(len(rows))]
    rng.shuffle(pos)
    out = []
    for (ctx, right, wrong), g in zip(rows, pos):
        w = list(wrong)
        rng.shuffle(w)
        out.append({"context": ctx, "choices": w[:g] + [right] + w[g:], "gold": g, "category": category})
    return out


def _near_years(rng, year, years, k=8):
    near = sorted((y for y in years if y != year), key=lambda y: (abs(y - year), y))[:k]
    return rng.sample(near, 3)


def facts_big_items(seed=4):
    rng = random.Random(seed)
    cats = {}

    cats["capital"] = _pool_rows(rng, CAPITALS, lambda c: f"The capital of {c} is")

    cont = [(c, k) for k, cs in CONTINENTS.items() for c in cs]
    cats["continent"] = _pool_rows(rng, cont, lambda c: f"{c[0].upper() + c[1:]} is a country in")

    langs = list(dict.fromkeys([l for _, l, _ in LANGUAGES] + LANGUAGE_POOL_EXTRA))
    rows = []
    for country, lang, also in LANGUAGES:
        wrong = rng.sample([x for x in langs if x != lang and x not in also], 3)
        rows.append((f"The official language of {country} is", " " + lang, [" " + w for w in wrong]))
    cats["language"] = rows

    cats["currency"] = _pool_rows(rng, CURRENCIES, lambda c: f"The currency of {c} is the")

    sym = dict(ELEMENTS)
    rows = _pool_rows(rng, ELEMENTS, lambda e: f"The chemical symbol for {e} is")
    name = {s: e for e, s in ELEMENTS}
    rev = [(s, name[s]) for s in ELEMENTS_REVERSE]
    rows += _pool_rows(rng, rev, lambda s: f"The chemical element with the symbol {s} is")
    assert all(sym[name[s]] == s for s in ELEMENTS_REVERSE)
    cats["element"] = rows

    rows = []
    for ctx, right, wrong in ASTRONOMY:
        if wrong is None:
            wrong = [" " + p for p in rng.sample([p for p in PLANETS if " " + p != right], 3)]
        rows.append((ctx, right, wrong))
    cats["astronomy"] = rows

    books = [(BOOK_CONTEXTS.get(t, f"{t} was written by"), a) for t, a in BOOKS] + EXTRA_AUTHOR_ITEMS
    cats["author"] = _pool_rows(rng, books, lambda c: c)

    cats["artwork"] = (_pool_rows(rng, PAINTINGS, lambda w: f"{w[0].upper() + w[1:]} was painted by") +
                       _pool_rows(rng, MUSIC, lambda w: f"{w[0].upper() + w[1:]} was composed by"))

    pairs = [(c, p) for c, p, _ in INVENTORS]
    cats["inventor"] = _pool_rows(rng, pairs, lambda c: c, {i: x for i, (_, _, x) in enumerate(INVENTORS) if x})

    cats["profession"] = _pool_rows(rng, PROFESSIONS, lambda p: f"{p} was a famous")
    pairs = [(p, c) for p, c, _ in BIRTHPLACES]
    cats["birthplace"] = _pool_rows(rng, pairs, lambda p: f"{p} was born in",
                                    {i: x for i, (_, _, x) in enumerate(BIRTHPLACES) if x})

    an = [(a, k) for k, xs in ANIMALS.items() for a in xs]
    cats["animal"] = _pool_rows(rng, an, lambda a: f"{a} are")

    cats["science"] = list(SCIENCE)

    years = sorted({y for _, y in DATES})
    cats["date"] = [(ctx, f" {y}", [f" {w}" for w in _near_years(rng, y, years)]) for ctx, y in DATES]

    cats["geography"] = list(GEOGRAPHY)

    out = []
    for cat, rows in cats.items():
        out.extend(_balanced(rng, cat, rows))
    return out
