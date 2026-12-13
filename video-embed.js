const YOUTUBE_ID = /(?:youtu\.be\/|[?&]v=|\/embed\/)([A-Za-z0-9_-]{11})/;

function embedVideo(video) {
  const match = YOUTUBE_ID.exec(video.youtube);
  if (!match) {
    return;
  }
  const frame = document.createElement("iframe");
  frame.src = "https://www.youtube-nocookie.com/embed/" + match[1];
  frame.title = video.title;
  frame.allow = "accelerometer; encrypted-media; gyroscope; picture-in-picture; fullscreen";
  frame.allowFullscreen = true;
  document.getElementById("player").replaceChildren(frame);
}
