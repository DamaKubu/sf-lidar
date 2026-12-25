"""Final video: the spoken lines and when each is said. Edit LINES or SECTIONS here; everything else follows."""
SECTIONS = [  # name, start, end, lines
    ("hook", 0.6, 13.6, [
        "A car door opens into the street.",
        "If I'm on a bike, that's often where the street leaves me room to ride.",
        "This is Jackson Street in San Francisco's Chinatown, built from a lidar scan."]),
    ("room", 14.2, 50.2, [
        "I used Ouster's public Rev8 sample recordings: car drives through Chinatown, Gough Street and the Embarcadero.",
        "To pass me legally, and clear of doors, a driver needs the car's width, three feet, me, and a metre for each parked row.",
        "On Gough and the Embarcadero that fits everywhere.",
        "On Jackson, parked cars take up more than a third of the road.",
        "A car can pass me clear of doors on only about a sixth of the street.",
        "Take away parking on one side and there's room the whole way."]),
    ("speed", 50.8, 92.0, [
        "So wider is better? The wide streets were also the fast ones.",
        "The recording car drove about 25 kilometres an hour on Gough and the Embarcadero. On Jackson, 13 and a half.",
        "The city's surveys agree. The posted limit is usually 25 miles an hour.",
        "But cars go from about 34 kilometres an hour on streets under 10 metres to about 44 on streets over 20.",
        "In Ouster's drone recording over Pacific Heights, I tracked 80 cars.",
        "On streets 12 to 16 metres wide, the median was 23 to 24, wide or not.",
        "So a narrower street alone doesn't slow cars. Friction seems to: parked cars, people, queues."]),
    ("walk", 92.6, 129.4, [
        "So narrow is the answer? It's quicker to cross.",
        "Jackson is about nine metres to cross. Up in Pacific Heights it's about fourteen.",
        "But Jackson's sidewalk is only about three metres. The city's guide asks for 3.7 on a shopping street.",
        "At its tightest, shop goods leave 1.1 metres.",
        "And a wheelchair needs kerb ramps. The city keeps a list.",
        "On streets under 10 metres wide, half the corners have a ramp. On wider streets, 72 to 83 percent.",
        "This whole stretch is on the city's High Injury Network."]),
    ("pick", 130.0, 156.2, [
        "So every street picks who it's for.",
        "The wide streets give cars room to pass me, and they give cars speed.",
        "The narrow street keeps cars slow, but pushes me into the door zone and leaves wheelchair users short of kerb ramps.",
        "No street I measured works for everyone.",
        "This is three drives and one driver. It shows a pattern, not proof.",
        "Part of the idea comes from the channel Not Just Bikes."]),
    ("play", 156.8, 172.6, [
        "I made a game of it: Door Zone Dash.",
        "You ride these blocks, with cars at speeds from the recordings.",
        "The finale adds it up: room to pass on 70 percent, only in the door zone on 30.",
        "Play it, and try to hold your lane."]),
]
TOTAL = 177.0
GAP = 0.28


def weight(line):
    """Speaking length: syllable-ish, with numbers spelled out and a little for full stops inside the line."""
    extra = sum(9 for w in line.replace(",", "").split() if any(c.isdigit() for c in w))
    return len(line) + extra + 6 * sum(line.count(c) for c in ".?:") + 2 * line.count(",")


def timed():
    out = []
    for name, start, end, lines in SECTIONS:
        total = sum(weight(l) for l in lines)
        room = end - start - GAP * (len(lines) - 1)
        t = start
        for line in lines:
            d = room * weight(line) / total
            out.append((name, round(t, 2), round(t + d, 2), line))
            t += d + GAP
    return out


if __name__ == "__main__":
    words = 0
    for name, start, end, lines in SECTIONS:
        n = sum(len(l.split()) for l in lines)
        words += n
        print(name, n, "words", f"{n / (end - start) * 60:.0f} wpm")
    print(words, "words")
    for name, a, b, line in timed():
        print(f"{a:6.2f} {b:6.2f} {name:6} {line}")
