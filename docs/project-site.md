# Project website

The project page lives in [`docs/index.html`](index.html). It includes the [architecture and equations](index.html#architecture), [manuscript table index](index.html#paper-tables), and [source data and scripts](index.html#sources). The site uses static HTML, CSS, and JavaScript. Python's standard-library HTTP server is enough for a local preview.

## Preview locally

Open `docs/index.html` directly for a quick preview. To exercise HTTP asset loading and
download behaviour, run this command from the REFORM repository root:

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open <http://127.0.0.1:8000/>. To check URL resolution under a project subpath, serve the repository root on a second port:

```sh
python -m http.server 8001 --bind 127.0.0.1
```

Open <http://127.0.0.1:8001/docs/>. Relative asset links should work in both previews and under GitHub Pages' repository-name prefix. Stop each server with `Ctrl+C`.

## Publish on GitHub Pages

1. Review the files in `docs/` before publication. Branch publishing serves this entire directory, including the Markdown guides.
2. Once the website changes are on the repository's `main` branch, open **Settings → Pages** on GitHub.
3. Under **Build and deployment**, choose **Deploy from a branch**. Select **main** and **/docs**, then save.
4. After the Pages deployment succeeds, use **Visit site** in the Pages settings. Verify that the project page, figures, and navigation load at the published address.

`docs/.nojekyll` tells GitHub Pages to serve the static site directly. Keep site asset URLs relative to `docs/index.html` and keep links to repository-only files pointed at their GitHub pages.

When changing the project page and its layout CSS together, use a new stylesheet filename. Keep the prior stylesheet available so cached copies of the previous HTML can still load their matching styles.

If you publish from a fork or configure a custom domain, update the absolute social preview URL to match the address shown in Pages settings.

See [GitHub's Pages publishing source documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) for permissions and deployment troubleshooting.
