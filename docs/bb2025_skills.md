# BB2025 skills and traits used by the 31 rosters

92 skills and traits appear in the starting positionals (data/bb2025/races/); the engine has 94 (Loner and Bloodlust have two variants each, `skill::NAMES`), each with its own input plane. Status:
All are simulated (code in `src/bb25/`: `moves.rs`, `block.rs`, `pass.rs`, `injury.rs`,
`special.rs`, `activation.rs`; new actions and the stock bot's values in `stock.rs`). Teams that use
each are listed; the simplifications are at the end.

**Tests** (`make test-bb2025`): `src/bb25/tests.rs` has one or more tests per skill and trait (51
tests), mostly exact: each sets up a small scene on an empty pitch, enumerates every dice outcome
of an action with the engine's own outcome enumeration, and compares the probability of a result
(a dodge made, a defender down, a ball caught, a player sent off...) with the dice arithmetic of
the rule. A few results can also come about through rare chains (a dropped ball bouncing back into
the same hands); those tests allow for that explicitly. `every_skill_is_tested` fails if any of
the 94 skills has no test. `test/bb2025.rs` adds whole-game checks: all 31 rosters load and play,
random games with every kind of action keep exact outcome probabilities summing to 1, and the
board stays consistent.

## Movement and agility

| Skill | Status | Teams |
|---|---|---|
| Dodge | **done** | 20 teams |
| Sidestep | **done** | Elven Union, Gnome, Necromantic Horror, Ogre, Snotling, Underworld Denizens |
| Jump Up | **done** | Amazon, Dark Elf, Gnome, Khorne, Night Goblin, Norse |
| Sprint | **done** | Chaos Dwarf, Dwarf, Halfling, Old World Alliance, Snotling, Wood Elf |
| Sure Feet | **done** | Chaos Dwarf |
| Leap | **done** | Wood Elf |
| Pogo | **done** | Goblin, Night Goblin, Snotling |
| Defensive | **done** | Amazon, Dwarf, Old World Alliance |
| Hit and Run | **done** | Amazon, Dark Elf |
| Diving Tackle | **done** | Dwarf, Old World Alliance |
| Shadowing | **done** | Chaos Dwarf, Dark Elf, Lizardmen, Night Goblin |
| Steady Footing | **done** | Bretonnian, High Elf, Nurgle |
| Unsteady | **done** | 7 teams |
| Juggernaut | **done** | Dwarf, Khorne, Lizardmen, Snotling, Vampire |
| Break Tackle | **done** | Dwarf, Orc |
| Prehensile Tail | **done** | Chaos Renegades, Lizardmen, Skaven, Underworld Denizens |
| Tentacles | **done** | Nurgle |
| Titchy | **done** | Norse, Ogre, Snotling, Underworld Denizens |
| Insignificant | **done** | Snotling, Underworld Denizens |

## Blocking and strength

| Skill | Status | Teams |
|---|---|---|
| Block | **done** | 17 teams |
| Wrestle | **done** | Bretonnian, Gnome, High Elf, Imperial Nobility |
| Tackle | **done** | Dwarf, Human, Old World Alliance, Shambling Undead |
| Frenzy | **done** | 13 teams |
| Horns | **done** | Chaos Chosen, Chaos Dwarf, Chaos Renegades, Khorne, Nurgle |
| Claws | **done** | High Elf, Khorne, Necromantic Horror, Norse, Vampire |
| Mighty Blow | **done** | 22 teams |
| Guard | **done** | Gnome |
| Stand Firm | **done** | 9 teams |
| Fend | **done** | Halfling, Imperial Nobility, Night Goblin |
| Dauntless | **done** | Bretonnian, Dwarf, Norse, Old World Alliance |
| Brawler | **done** | Black Orc, Chaos Dwarf, Tomb Kings |
| Grab | **done** | Black Orc |
| Arm Bar | **done** | Chaos Chosen |
| Strip Ball | **done** | Norse, Skaven, Underworld Denizens |
| Thick Skull | **done** | 20 teams |
| Iron Hard Skin | **done** | Chaos Dwarf |
| Disturbing Presence | **done** | Chaos Dwarf, Goblin, Night Goblin, Norse, Nurgle |
| Foul Appearance | **done** | Necromantic Horror, Nurgle |
| Hatred | **done** | Dwarf, Old World Alliance |

## Ball handling and passing

| Skill | Status | Teams |
|---|---|---|
| Sure Hands | **done** | 8 teams |
| Catch | **done** | 8 teams |
| Diving Catch | **done** | Elven Union |
| Pass | **done** | 15 teams |
| Safe Pass | **done** | Amazon, High Elf |
| Nerves of Steel | **done** | Bretonnian, Elven Union |
| On the Ball | **done** | Amazon, Lizardmen |
| Hail Mary Pass | **done** | Elven Union |
| Cloud Burster | **done** | High Elf |
| Dump-off | **done** | Dark Elf |
| Give and Go | **done** | Imperial Nobility |
| Fumblerooski | **done** | Elven Union |
| Safe Pair of Hands | **done** | Wood Elf |
| Punt | **done** | Dark Elf |
| Strong Arm | **done** | Gnome, Halfling, Old World Alliance, Wood Elf |
| My Ball | **done** | Gnome, High Elf |
| No Ball | **done** | Dwarf, Goblin, Necromantic Horror, Night Goblin, Norse |

## Big Guys and negative traits

| Skill | Status | Teams |
|---|---|---|
| Loner | **done** | 16 teams |
| Bone Head | **done** | 7 teams |
| Really Stupid | **done** | 9 teams |
| Unchannelled Fury | **done** | Chaos Chosen, Chaos Dwarf, Chaos Renegades, Khorne, Norse |
| Animal Savagery | **done** | Chaos Renegades, Skaven, Underworld Denizens |
| Take Root | **done** | Gnome, Halfling, Old World Alliance, Wood Elf |
| Animosity | **done** | Chaos Renegades, Underworld Denizens |
| Bloodlust | **done** | Vampire |
| Always Hungry | **done** | 8 teams |
| Drunkard | **done** | Norse |
| Squig Rage | **done** | Night Goblin |
| Squig Restraint | **done** | Night Goblin |
| Timmm-ber! | **done** | Gnome, Halfling, Old World Alliance |
| Decay | **done** | Nurgle, Tomb Kings |
| Regeneration | **done** | 13 teams |
| Plague Ridden | **done** | Nurgle |
| Pick-me-up | **done** | Norse, Nurgle |

## Special actions

| Skill | Status | Teams |
|---|---|---|
| Throw Team-mate | **done** | 15 teams |
| Kick Team-mate | **done** | Ogre |
| Right Stuff | **done** | 12 teams |
| Stunty | **done** | 14 teams |
| Swoop | **done** | Goblin |
| Stab | **done** | Chaos Dwarf, Dark Elf, Skaven, Underworld Denizens |
| Projectile Vomit | **done** | 8 teams |
| Breathe Fire | **done** | Chaos Dwarf |
| Hypnotic Gaze | **done** | Vampire |
| Chainsaw | **done** | Goblin |
| Bombardier | **done** | Goblin, Snotling |
| Ball & Chain | **done** | Goblin, Night Goblin |
| Secret Weapon | **done** | Dwarf, Goblin, Snotling |
| Dirty Player | **done** | Dwarf, Goblin, Snotling |
| Eye Gouge | **done** | Necromantic Horror, Shambling Undead |
| Monstrous Mouth | **done** | Night Goblin |
| Taunt | **done** | Goblin, Night Goblin, Orc |
| Trickster | **done** | Gnome |
| Pro | **done** | Imperial Nobility |

## Choices and simplifications

**Our own choices are decisions.** The engine plays one whole activation per action, so a choice
that comes up during it is declared with the action, as a plan ("if the target is pushed, do not
follow up"), and the agent picks among these variants like among any other actions
(`src/bb25/options.rs`, `Action::Opt`): following up or not (every block; Frenzy and the target's
Taunt still force it), the push square with Grab, using Wrestle or not, the Hit and Run step (or
none), where Give and Go moves on to (or not), where Fumblerooski leaves the ball, and Ball & Chain
rushes (0-2). Throw / Kick Team-mate can move first; Hail Mary Pass can target an empty square.
The variant without a wrapper keeps the defaults below. This costs some speed: BB2025 self-play is
roughly a quarter slower.

**The opponents' choices during our turn stay fixed rules** (the search has one side to move):
Sidestep and Trickster pick the square with the fewest markers / the fewest block dice for the
attacker; Stand Firm, Fend and the defender's Wrestle (when it beats the normal Both Down) are
always used; Diving Tackle is used against the ball carrier only; Dump-off passes only to an
unmarked team-mate in Quick range; Shadowing and Tentacles always try.

**Other fixed rules:** Strip Ball, Eye Gouge, Safe Pair of Hands (the best adjacent square),
Brawler (on a bad Both Down) and Hatred are always used; Swoop is always used, facing the
opponents' end zone; Squig Rage with no opponent to block leaves the player Distracted (never hits
a team-mate); Ball & Chain faces the nearest standing opponent; a player who catches or
intercepts a bomb throws it on at the square hitting most of its opponents.

**Simplifications that remain:**
- **Bloodlust**: the vampire does not plan to end next to a Thrall; a failed roll keeps the
  declared action.
- **Animal Savagery**: after lashing out at a team-mate, the declared action goes on.
- **Decay, Plague Ridden, Masters of Undeath**: the Casualty table is not modelled (a Casualty
  misses the rest of the game); a Dead result (1 in 8, 3 in 16 with Decay) is rolled only for
  raising a new Lineman. Post-game hiring does not apply.
- **Shadowing** counts its uses per turn (at most MA) outside the table key.
- **Insignificant** is a roster rule (checked by the builds), nothing to simulate.
- **Core rules added with them:** fouls (assists, sent off on doubles, Argue the Call on a 6),
  jumping over Prone or Stunned players, standing up with MA 2 or less (4+), the Team Captain's
  free re-roll on a natural 6, Swarming (D3 extra Snotling Linemen behind the line), On the Ball
  and Diving Catch at the kick-off.
