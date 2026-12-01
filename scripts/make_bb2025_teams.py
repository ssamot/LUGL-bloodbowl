#!/usr/bin/env python3
"""Write data/bb2025/teams/<race>.toml: one typical 1,000k starting build per race.

Each build is a common starting choice (key positionals first, linemen to fill 11+ players, then
re-rolls). No apothecary or inducements: the engine does not model them. Human keeps its own file
(the botbowl-shaped team the network is evaluated with). Run again after editing BUILDS.
"""
import os
import sys
import tomllib

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "bb2025")

# race file -> (re-rolls, [(position, count)], captain position or None)
BUILDS = {
    "amazon": (3, [("Jaguar Warrior", 2), ("Piranha Warrior", 2), ("Python Warrior", 1), ("Eagle Warrior", 6)], None),
    "black_orc": (2, [("Black Orc", 6), ("Trained Troll", 1), ("Goblin Bruiser", 4)], None),
    "bretonnian": (3, [("Grail Knight", 2), ("Bretonnian Knight Catcher", 1), ("Bretonnian Knight Thrower", 1), ("Bretonnian Squire", 8)], None),
    "chaos_chosen": (2, [("Chaos Chosen", 4), ("Minotaur", 1), ("Beastman Lineman", 6)], None),
    "chaos_dwarf": (3, [("Chaos Dwarf Blocker", 4), ("Bull Centaur", 2), ("Hobgoblin Lineman", 5)], None),
    "chaos_renegades": (3, [("Minotaur", 1), ("Ogre", 1), ("Renegade Human Thrower", 1), ("Renegade Dark Elf", 1), ("Renegade Skaven", 1),
                            ("Renegade Orc", 1), ("Renegade Goblin", 1), ("Renegade Human", 4)], None),
    "dark_elf": (2, [("Dark Elf Blitzer", 2), ("Witch Elf", 2), ("Dark Elf Runner", 1), ("Dark Elf Lineman", 6)], None),
    "dwarf": (1, [("Dwarf Blitzer", 2), ("Troll Slayer", 2), ("Dwarf Runner", 1), ("Dwarf Lineman", 6)], None),
    "elven_union": (2, [("Elf Blitzer", 2), ("Elf Catcher", 2), ("Elf Thrower", 1), ("Elf Lineman", 6)], None),
    "gnome": (3, [("Altern Forest Treeman", 2), ("Woodland Fox", 2), ("Gnome Illusionist", 2), ("Gnome Beastmaster", 2), ("Gnome Lineman", 6)], None),
    "goblin": (3, [("Trained Troll", 2), ("Looney", 1), ("Bomma", 1), ("'Ooligan", 1), ("Doom Diver", 1), ("Fanatic", 1), ("Pogoer", 1),
                   ("Goblin Lineman", 4)], None),
    "halfling": (3, [("Athel Forest Treeman", 2), ("Halfling Hefty", 2), ("Halfling Catcher", 2), ("Halfling Hopeful", 10)], None),
    "high_elf": (1, [("Dragon Prince", 2), ("White Lion", 2), ("Phoenix Warrior", 1), ("High Elf Lineman", 6)], None),
    "imperial_nobility": (2, [("Noble Blitzer", 2), ("Imperial Thrower", 1), ("Bodyguard", 3), ("Ogre", 1), ("Imperial Retainer", 4)], None),
    "khorne": (1, [("Bloodspawn", 1), ("Bloodseeker", 4), ("Khorngor", 2), ("Bloodborn Marauder", 4)], None),
    "lizardmen": (1, [("Kroxigor", 1), ("Saurus Blocker", 6), ("Skink Lineman", 4)], None),
    "necromantic_horror": (1, [("Werewolf", 2), ("Flesh Golem", 2), ("Ghoul Runner", 2), ("Wraith", 2), ("Zombie Lineman", 3)], None),
    "night_goblin": (3, [("Trained Troll", 1), ("Squig Hopper", 2), ("Cave Squig", 2), ("Squig Wrangler", 1), ("Squig Herder", 1),
                         ("Night Goblin Lineman", 4)], None),
    "norse": (2, [("Valkyrie", 2), ("Norse Berserker", 2), ("Ulfwerener", 2), ("Beer Boar", 2), ("Norse Raider", 5)], None),
    "nurgle": (2, [("Rotspawn", 1), ("Bloater", 4), ("Pestigor", 2), ("Rotter", 4)], None),
    "ogre": (2, [("Ogre Blocker", 4), ("Ogre Runt Punter", 1), ("Gnoblar Lineman", 7)], None),
    "old_world_alliance": (2, [("Ogre", 1), ("Human Blitzer", 1), ("Dwarf Blitzer", 1), ("Troll Slayer", 1), ("Human Thrower", 1),
                               ("Human Catcher", 1), ("Dwarf Runner", 1), ("Human Lineman", 4)], None),
    "orc": (3, [("Orc Blitzer", 2), ("Big Un Blocker", 2), ("Orc Thrower", 1), ("Troll", 1), ("Orc Lineman", 5)], "Orc Thrower"),
    "shambling_undead": (2, [("Mummy", 2), ("Wight Blitzer", 2), ("Ghoul Runner", 2), ("Skeleton Lineman", 4), ("Zombie Lineman", 2)], None),
    "skaven": (2, [("Rat Ogre", 1), ("Skaven Blitzer", 2), ("Gutter Runner", 2), ("Skaven Thrower", 1), ("Skaven Clanrat", 6)], None),
    "snotling": (4, [("Pump Wagon", 2), ("Trained Troll", 2), ("Fun-hoppa", 2), ("Stilty Runna", 2), ("Fungus Flinga", 2), ("Snotling Lineman", 6)], None),
    "tomb_kings": (2, [("Tomb Guardian", 4), ("Tomb Kings Blitzer", 2), ("Tomb Kings Thrower", 1), ("Skeleton Lineman", 4)], None),
    "underworld_denizens": (2, [("Troll", 1), ("Rat Ogre", 1), ("Skaven Blitzer", 1), ("Gutter Runner", 1), ("Skaven Thrower", 1),
                                ("Skaven Clanrat", 3), ("Goblin Lineman", 3), ("Snotling Lineman", 2)], None),
    "vampire": (3, [("Vargheist", 1), ("Vampire Blitzer", 2), ("Vampire Runner", 1), ("Vampire Thrower", 1), ("Thrall Lineman", 6)], None),
    "wood_elf": (1, [("Wardancer", 2), ("Wood Elf Catcher", 2), ("Wood Elf Thrower", 1), ("Wood Elf Lineman", 6)], None),
}


def main():
    bad = 0
    for race, (rr, players, captain) in BUILDS.items():
        r = tomllib.load(open(os.path.join(ROOT, "races", race + ".toml"), "rb"))
        pos = {p["name"]: p for p in r["positions"]}
        cost = rr * r["reroll_cost"]
        n = 0
        for name, k in players:
            p = pos[name]
            assert k <= p["max"], (race, name)
            cost += k * p["cost"]
            n += k
        ok = cost <= 1_000_000 and 11 <= n <= 16
        bad += not ok
        print(f"{race:22s} {n:2d} players, {rr} re-rolls, {cost // 1000:4d}k {'' if ok else '  <-- INVALID'}")
        lines = [f"# Typical 1,000k BB2025 starting build ({cost // 1000}k; scripts/make_bb2025_teams.py).",
                 f'name = "{r["name"]}"', f'race = "{r["name"]}"', f"rerolls = {rr}", ""]
        for name, k in players:
            lines += ["[[players]]", f'position = "{name}"', f"count = {k}"]
            if name == captain:
                lines.append('extra_skills = ["Pro"]   # Team Captain')
            lines.append("")
        with open(os.path.join(ROOT, "teams", race + ".toml"), "w") as f:
            f.write("\n".join(lines))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
