# How we define the waist

FIP Rule 6 requires the serve to be struck at or below the server's waist. This note says how the
system measures that waist. It answers the open question in architecture §13 for issue #29.

## Definition

The waist height is a fixed share of the way from the player's **hip midpoint** up to their
**shoulder midpoint** (both from the 3D skeleton), at the moment of contact.

- The hip joints a pose model finds sit at the top of the thigh bone, below the waistline the rule
  refers to. Measured as a share of standing height, the hip joints sit at about 53%, the waist at
  about 60% and the shoulders at about 82%, so the waist is about a quarter of the way from hips to
  shoulders: `skeleton.waist_share_of_hip_to_shoulder: 0.25` in `config/judge.yaml`.
- Because it rides on the hips and shoulders, the waist scales with each body and moves with the
  player: it drops when they bend their knees and rises when they straighten. Nobody is measured.

## Still to agree

- **The waistline mark itself.** Check the 25% share against the exact wording of FIP Rule 6 and
  against a few players before the evaluation, and quote the rule here once checked.
- **Bending at contact.** The definition follows the hips, so a player who crouches lowers their
  waist. A player who leans forward also brings the shoulders down, which lowers the waist a little
  more. Confirm this matches how umpires call it.
