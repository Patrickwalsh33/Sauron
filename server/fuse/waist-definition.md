# How we define the waist

FIP Rule 6 requires the serve to be struck at or below the server's waist. This note says how the
system measures that waist. It answers the open question in architecture §13 for issue #29.

## Definition

The waist height is the height of the player's **hip midpoint** (halfway between the left and right
hip joints of the 3D skeleton) **plus a per-player offset**, at the moment of contact.

- The hip joints a pose model finds sit at the top of the thigh bone, below the waistline the rule
  refers to. The gap differs between players and with clothing, so it is measured, not assumed.
- The offset is fixed for a session. Because it rides on the hips, the waist moves with the player:
  it drops when they bend their knees and rises when they straighten.

## Measuring the offset

1. At the start of a session each player stands still, upright, next to the marked pole for 2 s.
2. Read the pole at the player's waistline (where the waistband of their shorts sits).
3. `calibrate_waist_offset_m` in `server/fuse/waist.py` takes the median hip-midpoint height over
   those 2 s and returns the pole reading minus it.

## Still to agree

- **The waistline mark itself.** We use the waistband. Check this against the exact wording of
  FIP Rule 6 before the evaluation, and quote the rule here once checked.
- **Bending at contact.** The definition follows the hips, so a player who crouches lowers their
  waist. Confirm this matches how umpires call it.
