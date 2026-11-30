# What came over from gta6-clips

gta6-clips was a friend's take on the same idea: a pipeline for GTA 6 clips with a Telegram bot as the
interface. Its strongest parts are now part of PeakCut, inside the one web app. The Telegram bot was left out on
purpose: everything is done on PeakCut's own pages.

## Find videos (new page, `studio/hunt.py`)

**Find videos** in the sidebar looks for fresh videos to clip, with no API keys:

- **Twitch clips** of a list of channels (each channel's most viewed clips of the last day and week). When a game is
  set, only clips from that game are kept.
- **YouTube search** for a list of phrases, sorted by views, from today or this week, English only if you like.
- **Kick clips** of a list of channels.

Everything found is **ranked by popularity**: views per hour since posting and total views, likes and comments per
view, words in the title that usually mean a good moment, a streamer's own clip up, other people's compilations,
money glitches and leaks down.

Then **the AI looks before anything is downloaded** (if an AI key is set): title, description, numbers, top
comments and the thumbnail of the best finds, and it guesses how likely a clip-worthy moment is inside. Its guess
weighs most in the ranking, and videos it does not believe in are hidden. This works with any AI service in
Settings, AI (gta6-clips needed Gemini); without pictures it is asked with words only.

Press **Clip it** on one video, tick a few, or **Clip the top N**. Each becomes an ordinary video under All videos
or under the creator you choose. The lists (channels, searches, title words, minimum views) are filled in for GTA 6
and can be changed under **Search settings**.

## A video added twice

The same video added again (any spelling of its address: `youtu.be/x`, `watch?v=x&t=40`, a Short, a Twitch clip
under the channel or under clips.twitch.tv) and the same part of it is noticed, and PeakCut asks before clipping it
twice. A file uploaded twice is recognised by its contents and marked on the video.

## Loudness, measured robustly (`brain.loud_zscore`)

Before, "how much louder than usual" divided by the standard deviation. The loud moments we look for inflate that
number themselves, and so do silent seconds (about -100 dB) in a stream with pauses, so a real scream could measure
as barely loud and never be marked (LOUD). Now it is the median and the median distance from it, with silence counted
as -60 dB and a smallest spread of 1.5 dB: a scream stands out as much as it should. Reaction words and sounds
("what", "no way", laughing) are also marked (SHOUT) for the AI, and the no-AI fallback picks moments with the cause
before the peak and the reaction after it.

## The editor (`brain.py`: HEAD, RULES, GAME_RULES)

The prompt that picks moments and writes the text is the friend's "head editor", which is stricter and writes better
hooks:

- a moment must be understood by a stranger in 1 to 2 seconds; a trigger you can see plus a reaction, never just a
  loud streamer; a fixed scoring scale with examples; one strong clip beats five average ones;
- **three hooks** of different techniques chosen by the kind of clip (a dumb fail, chaos, a scare, a bug, a find...),
  never giving the payoff away. They show under **Big text** on the clip: click one, then **Save and re-make**;
- a short description of the scene, shown on the clip;
- new kinds of clip: bug, physics, easter egg, reaction.

## Smart edit (`studio/montage.py`)

After a clip is chosen and before it is rendered, the AI is shown that clip's words with their times, the loudness
every half second, the hard cuts in the picture and a strip of frames, and it plans the edit:

- exact bounds (moved at most 8 seconds; never when you set them yourself),
- **dead air cut out**, with a breath left at each joint,
- **punch-in zooms** on the hit (not on layouts with a webcam picture, which a zoom would move),
- a **slow-motion replay** of a visual payoff, behind a short white flash,
- key words coloured in the captions.

Every plan is checked before use, so a strange answer cannot break a clip; if the edited version cannot be made, the
clip is made plain. Without an AI key a plain plan is made in code (long silent pauses cut, one punch-in on the
loudest moment). It is on by default: **Smart edit** under Options when adding a video, and on each clip.

## Tests

`tests/test_merge.py` covers all of the above, including rendering an edited clip for real; it runs with
`python tests/run.py`.
