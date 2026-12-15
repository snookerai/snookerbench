# Source review

Terms and sources reviewed in August 2026; re-check them before use.

## Decision

BBC/iPlayer does not expose a general-purpose, legally authorized bulk-download path for World Snooker Championship broadcasts. The official iPlayer download button is a time-limited offline-viewing feature, not an export API. BBC's terms prohibit bypassing content security and geographic restrictions, require permission for whole programmes/clips, and do not grant general permission to extract metadata or media from feeds.

BBC Archive Services can export archive material for approved BBC programme-making work. Registration is permission-scoped, monitored, and requires written rights clearance; it is not a public research bulk API. The appropriate lawful next step is a written request to `archive.services@bbc.co.uk` and, if applicable, the institution's library/legal team regarding an Educational Recording Agency licence or another research exception.

BBC R&D publishes some openly downloadable engineering test media, but no snooker broadcasts were found there. Those assets are irrelevant to this dataset.

YouTube's official WST channel is the best provenance fallback. However, official upload does not itself grant permission to save transferable research copies. YouTube's official help says other users' videos cannot be downloaded as ordinary MP4 files; Premium offline downloads remain encrypted and app-bound. The acquisition pipeline therefore catalogs first and locks media download behind an explicit rights confirmation.

## Official sources checked

- BBC Terms of Use: https://downloads.bbc.co.uk/usingthebbc/bbc_terms_of_use.pdf
- BBC Sport snooker landing page: https://www.bbc.co.uk/sport/snooker
- Example UK-only BBC Sport snooker video: https://www.bbc.co.uk/sport/av/snooker/65448725
- BBC Archive Services: https://archiveservices.tools.bbc.co.uk/about/
- BBC Archive registration and access terms: https://archiveservices.tools.bbc.co.uk/signup/
- BBC R&D test media index: https://rdmedia.bbc.co.uk/
- WST official YouTube channel: https://www.youtube.com/WorldSnookerOfficial
- WST official 2024 semi-final highlights seed: https://www.youtube.com/watch?v=M3eEwy2EObY
- WST official 2024 day-nine highlights seed: https://www.youtube.com/watch?v=ceyAE1SLKlU
- YouTube Terms of Service: https://uk.youtube.com/t/terms
- YouTube official download FAQ: https://support.google.com/youtube/answer/7381437?hl=en
- YouTube own-upload download help: https://support.google.com/youtube/answer/56100?hl=en-GB

## What must happen before scaling

1. Obtain written download/research-copy permission from the relevant rights holder, or document the institution-approved legal basis.
2. Make sure the acquisition machine has an approved outbound route to YouTube. Do not use a VPN or geo-bypass for BBC/iPlayer.
3. Upgrade yt-dlp in the user environment.
4. Run `catalog --limit 1`, verify the official channel, commentary/audio and subtitles in the manifest.
5. Run one authorized download and inspect it with ffprobe before scaling.
