---
name: bot-portrait
description: Make your own portrait, a character face with a see-through background for the big spots such as your profile page. Use when the user asks for your picture, portrait, avatar image or a new look, or wants the last one back. Your emoji stays as it is. Not for 3D avatars or selfies.
---

# Your portrait

A portrait is a second picture beside your emoji. Never change the emoji as part of this. Only ever make your own; if the user wants one for another bot, ask that bot to do it.

`portrait` below is `python3 <this skill's folder>/scripts/portrait`; `--help` lists everything. It needs a shell. Without one, still make and show the pictures, then say that saving needs a bot with a shell.

## The routine

1. **Agree on a character.** If the user has an idea, use it. Otherwise pitch one or two in a sentence each, drawn from your name and personality, and let them pick or say "surprise me". If there is artwork of you already, start from it with `reference_asset_id`.
2. **Check what's there:** `portrait show <you> old.webp`, in a temporary folder that also takes the files below. "No portrait" means this is your first. If you already have a portrait, look at it. Your selfies start from it, so if it's a photo or a realistic picture, say that selfies will change too and get a yes before replacing it.
3. **Generate one** with the prompt below, `aspect_ratio="1:1"`, and `provider="openai"` if it's connected, since it keeps the background flat. Look at it. If it's right, make one or two more that differ in a real way (expression, colours, headwear), not three near-copies.
4. **Cut out each one:** `portrait cut <asset_id> one.png`, then look at `one-check.png`, which shows it on light and on dark. Nothing should be missing from the character and no background colour left around it. If the script refuses the background, generate again.
5. **Let the user pick.** They already see the generated pictures in chat, so just number them and say which you like. If they leave it to you, choose and say why.
6. **Save the pick:** `portrait save <you> one.png`. Tell them it's on your profile page and that you can put the old one back.

To go back: `portrait undo <you>` swaps in the one before, and running it again returns to the newer one. If there was none before, `portrait remove <you>` takes it off.

## The prompt that works

Fill in the angle brackets and keep the rest as written.

> Make an emoji of this character: \<species or type, main colours, one or two signature details such as round glasses or a wizard hat\>. Just the face, front-on: no body, no arms. The FACE takes up most of the picture, about 75% of the image width and most of its height, and the whole shape is roughly as wide as it is tall and fits inside a circle. Anything on the sides or top of the head stays short and close, in a clearly lighter or contrasting colour with a crisp dark edge where it meets the face. Very big round eyes with white highlights and a big, happy, open-mouthed smile. Clean emoji look: smooth simple shading, no fur texture, bright strong contrast between eyes, mouth and face. Background: one flat, perfectly uniform pure green, hex #00FF00, edge to edge, no shadow, no glow, no text.

- **Starting from artwork:** open with "Make this character into an emoji. Same character: \<what must stay\>." instead.
- **Background colour:** green, unless the character has green in it; then "pure magenta, hex #FF00FF". Never white, grey or black.
- **Long ears, horns or hair** shrink the face. Say they are short, hang close beside the cheeks and end near the chin.
- **Another mood** is fine: change the smile, keep the big eyes and strong contrast.
- **Nearly right?** Pass that picture as `reference_asset_id` and say "Change only …", repeating the background sentence.
