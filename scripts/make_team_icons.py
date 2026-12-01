#!/usr/bin/env python3
"""Rebuild the team icons in assets.zip (bb2025/icons/: one generic icon per team for the Elo
charts) from game-icons.net.

    git clone --depth 1 https://github.com/game-icons/icons /tmp/gi
    cd /tmp/gi && python /path/to/scripts/make_team_icons.py /path/to/assets.zip

Needs cairosvg. The icons are CC BY 3.0: bb2025/icons/ATTRIBUTION.md goes into the zip with them.
Other entries of the zip are kept.
"""
import os, re, sys, tempfile, zipfile, cairosvg
M = {
 "amazon":"spear-feather","black_orc":"orc-head","bretonnian":"templar-shield","chaos_chosen":"horned-helm",
 "chaos_dwarf":"anvil","chaos_renegades":"daemon-skull","dark_elf":"flying-dagger","dwarf":"dwarf-face",
 "elven_union":"elf-ear","gnome":"pointy-hat","goblin":"goblin-head","halfling":"cooking-pot","high_elf":"eagle-emblem",
 "human":"knight-banner","imperial_nobility":"imperial-crown","khorne":"bloody-sword","lizardmen":"lizardman",
 "necromantic_horror":"direwolf","night_goblin":"evil-moon","norse":"viking-helmet","nurgle":"fly","ogre":"ogre",
 "old_world_alliance":"griffin-shield","orc":"boar-tusks","shambling_undead":"shambling-zombie","skaven":"rat",
 "snotling":"mushrooms-cluster","tomb_kings":"mummy-head","underworld_denizens":"goo-skull","vampire":"vampire-dracula",
 "wood_elf":"willow-tree"}
zpath = sys.argv[1]
out = tempfile.mkdtemp()
rows = []
for race, icon in sorted(M.items()):
    src = [d for d in os.listdir(".") if os.path.isfile(os.path.join(d, icon + ".svg"))][0]
    svg = open(os.path.join(src, icon + ".svg")).read()
    svg = svg.replace('<path d="M0 0h512v512H0z"/>', "")          # drop the black square
    svg = svg.replace('fill="#fff"', 'fill="#1f2328"')            # dark ink on transparent
    open(os.path.join(out, race + ".svg"), "w").write(svg)
    cairosvg.svg2png(bytestring=svg.encode(), write_to=os.path.join(out, race + ".png"), output_width=96, output_height=96)
    rows.append(f"| {race} | {icon} | {src} |")
author = {"lorc": "Lorc", "delapouite": "Delapouite", "caro-asercion": "Caro Asercion", "skoll": "Skoll"}
with open(os.path.join(out, "ATTRIBUTION.md"), "w") as f:
    f.write("# Team icons\n\nOne icon per BB2025 team for the Elo charts (`scripts/plot_elo.py`). They are not the\n"
            "teams' official logos: they are generic icons from game-icons.net\n"
            "(https://game-icons.net, https://github.com/game-icons/icons), licensed under\n"
            "Creative Commons Attribution 3.0 (https://creativecommons.org/licenses/by/3.0/).\n"
            "Changes: background removed, recoloured, rasterised to 96x96 PNG.\n\n| Team | Icon | Author |\n|---|---|---|\n")
    for r in rows:
        race, icon, src = [x.strip() for x in r.strip("|").split("|")]
        f.write(f"| {race} | {icon} | {author.get(src, src)} |\n")
# rewrite the zip: everything else as it was, the icons new
keep = {}
if os.path.exists(zpath):
    with zipfile.ZipFile(zpath) as z:
        keep = {n: z.read(n) for n in z.namelist() if not n.startswith("bb2025/icons/")}
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for n, b in keep.items():
        z.writestr(n, b)
    for f in sorted(os.listdir(out)):
        z.write(os.path.join(out, f), "bb2025/icons/" + f)
print(f"{len(rows)} icons -> {zpath}")
