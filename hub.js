const BALMY_NOTE = "Murals replaced with invented imagery out of respect for the artists' rights";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text) {
    node.textContent = text;
  }
  return node;
}

function link(href, label, className) {
  const a = el("a", className, label);
  a.href = href;
  return a;
}

function picture(project, mainHref) {
  if (!project.image) {
    const blank = el("div", "thumb blank", project.status || project.title);
    return blank;
  }
  const img = el("img", "thumb");
  img.src = project.image;
  img.alt = project.imageAlt;
  img.loading = "lazy";
  img.decoding = "async";
  if (!mainHref) {
    return img;
  }
  const a = link(mainHref, "", "thumb-link");
  a.append(img);
  return a;
}

function mainHrefOf(project) {
  if (project.youtube) {
    return project.youtube;
  }
  return project.link;
}

function card(project, featured) {
  const mainHref = mainHrefOf(project);
  const article = el("article", featured ? "card hero" : "card");
  article.id = project.id;
  article.append(picture(project, mainHref));

  const body = el("div", "body");
  body.append(el("p", "kind", project.kind + " · " + project.place));
  body.append(el("h2", "", project.title));
  body.append(el("p", "blurb", project.blurb));

  const actions = el("p", "actions");
  if (project.link) {
    actions.append(link(project.link, project.linkLabel, "button"));
  }
  if (project.youtube) {
    actions.append(link(project.youtube, "Watch on YouTube", "button"));
  }
  if (!project.youtube && project.status) {
    actions.append(el("span", "status", project.status));
  }
  for (const extra of project.extraLinks) {
    actions.append(link(extra.href, extra.label, "extra"));
  }
  body.append(actions);

  if (project.balmy) {
    body.append(el("p", "note", BALMY_NOTE));
  }
  article.append(body);
  return article;
}

async function main() {
  const res = await fetch("projects.json");
  const data = await res.json();
  document.getElementById("featured").append(card(data.featured, true));
  const grid = document.getElementById("projects");
  for (const project of data.projects) {
    grid.append(card(project, false));
  }
}

main();
