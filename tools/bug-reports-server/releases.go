package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"time"
)

// Which release has a fix is worked out from GitHub's public API: it lists the releases, and the commits in each one.
// The fix is the merge commit of the linked pull request. So a release doesn't have to say what it fixes.

const (
	releasesEvery = 15 * time.Minute
	// GitHub allows 60 requests an hour from an address without a login, and other programs may share the address.
	githubRequests = 10
	// Open pull requests are asked about in every round. This part of the requests is kept for the releases themselves.
	releaseRequests = 5
	githubTimeout   = 20 * time.Second
	maxGitHubAnswer = 16 << 20
	commitsPerPage  = 100
	// nextNightly is what a person picks as fixed_in for a fix that is merged and not in a nightly yet.
	nextNightly   = "next-nightly"
	releaseBranch = "nx2"
)

var (
	nightlyTag    = regexp.MustCompile(`^nightly(-\d{4}-\d{2}-\d{2}(-\d+)?)?$`)
	builtFrom     = regexp.MustCompile(`\b[0-9a-f]{40}\b`)
	ownIssue      = regexp.MustCompile(`(?i)^https://github\.com/zortos293/lichii/(?:issues|pull)/([0-9]+)$`)
	errGitHubBusy = errors.New("the request limit of this round is used up")
)

// published is a release that players can download. A nightly has the tag that its reports have, nightly-<commit>,
// because the one on GitHub moves.
type published struct {
	tag, commit, name string
	at                int64
}

func (p published) nightly() bool { return p.commit != "" }

// fix is a problem marked fixed, with the releases found to have it so far.
type fix struct {
	problem, statusAt int64
	issue, fixedIn    string
	commit            string
	commitAt          int64
	nightly, stable   string
}

// commitList is the newest commits of a release, down to since. A long one is read over several rounds.
type commitList struct {
	since int64
	pages int
	done  bool
	used  bool
	has   map[string]bool
}

type releaseWatch struct {
	base    string
	left    int
	commits map[string]*commitList
}

func (g *releaseWatch) get(ctx context.Context, path string, value any) error {
	if g.left == 0 {
		return errGitHubBusy
	}
	g.left--
	ctx, cancel := context.WithTimeout(ctx, githubTimeout)
	defer cancel()
	r, err := http.NewRequestWithContext(ctx, http.MethodGet, g.base+path, nil)
	if err != nil {
		return err
	}
	r.Header.Set("Accept", "application/vnd.github+json")
	r.Header.Set("User-Agent", "lichii-bug-reports")
	res, err := http.DefaultClient.Do(r)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	switch res.StatusCode {
	case http.StatusOK:
		return json.NewDecoder(io.LimitReader(res.Body, maxGitHubAnswer)).Decode(value)
	case http.StatusNotFound:
		return errNotFound
	}
	return fmt.Errorf("GitHub answered HTTP %d", res.StatusCode)
}

func (g *releaseWatch) releases(ctx context.Context) ([]published, error) {
	var list []struct {
		Tag       string    `json:"tag_name"`
		Name      string    `json:"name"`
		Body      string    `json:"body"`
		Draft     bool      `json:"draft"`
		Published time.Time `json:"published_at"`
		Assets    []struct {
			Name string `json:"name"`
		} `json:"assets"`
	}
	if err := g.get(ctx, "/releases?per_page=100", &list); err != nil {
		return nil, err
	}
	var found []published
	for _, r := range list {
		if r.Draft || len(r.Assets) == 0 {
			continue
		}
		name := cleanLine(r.Name, maxField)
		if stableNumber(r.Tag) > 0 {
			found = append(found, published{tag: r.Tag, name: name, at: r.Published.Unix()})
			continue
		}
		// The release of a day stays when it gets a newer build, so its own dates are too early.
		built, err := time.Parse(nightlyName, r.Name)
		if commit := builtFrom.FindString(r.Body); err == nil && commit != "" && nightlyTag.MatchString(r.Tag) {
			found = append(found, published{"nightly-" + commit[:10], commit, name, built.Unix()})
		}
	}
	return found, nil
}

type commitInfo struct {
	SHA    string `json:"sha"`
	Commit struct {
		Committer struct {
			Date time.Time `json:"date"`
		} `json:"committer"`
	} `json:"commit"`
}

func (g *releaseWatch) newestCommit(ctx context.Context, ref string, until int64) (string, int64, error) {
	q := url.Values{"sha": {ref}, "per_page": {"1"}}
	if until != 0 {
		q.Set("until", timestamp(until))
	}
	var list []commitInfo
	if err := g.get(ctx, "/commits?"+q.Encode(), &list); err != nil {
		return "", 0, err
	}
	if len(list) == 0 {
		return "", 0, errNotFound
	}
	return list[0].SHA, list[0].Commit.Committer.Date.Unix(), nil
}

// mergedAs finds the commit that a pull request became. A pull request that is still open has none yet, and waits is true.
func (g *releaseWatch) mergedAs(ctx context.Context, number string) (commit string, at int64, waits bool, err error) {
	var pull struct {
		State  string    `json:"state"`
		Merged time.Time `json:"merged_at"`
		Commit string    `json:"merge_commit_sha"`
		Base   struct {
			Ref string `json:"ref"`
		} `json:"base"`
	}
	err = g.get(ctx, "/pulls/"+number, &pull)
	switch {
	case errors.Is(err, errNotFound): // an issue
		return "", 0, false, nil
	case err != nil:
		return "", 0, false, err
	case pull.State == "open":
		return "", 0, true, nil
	case pull.Merged.IsZero() || pull.Base.Ref != releaseBranch:
		return "", 0, false, nil
	}
	return pull.Commit, pull.Merged.Unix(), false, nil
}

// commitOf finds the commit from which on a release has the fix. Without a merged pull request, that is the build the
// person picked, or the newest commit when the problem was marked fixed, because a fix is merged by then.
func (g *releaseWatch) commitOf(ctx context.Context, f fix, known []published) (string, int64, error) {
	if match := ownIssue.FindStringSubmatch(f.issue); match != nil {
		commit, at, waits, err := g.mergedAs(ctx, match[1])
		if err != nil || waits || commit != "" {
			return commit, at, err
		}
	}
	for _, r := range known {
		if r.tag != f.fixedIn {
			continue
		}
		if r.nightly() {
			return r.commit, r.at, nil
		}
		return g.newestCommit(ctx, r.tag, 0)
	}
	return g.newestCommit(ctx, releaseBranch, f.statusAt)
}

// contains reads which commits a release has, once for each release, and answers for one of them.
func (g *releaseWatch) contains(ctx context.Context, r published, commit string, since int64) (bool, error) {
	list := g.commits[r.tag]
	if list == nil || since < list.since {
		list = &commitList{since: since, has: map[string]bool{}}
		g.commits[r.tag] = list
	}
	list.used = true
	ref := r.commit
	if ref == "" {
		ref = r.tag
	}
	for !list.done && !list.has[commit] {
		var page []commitInfo
		q := url.Values{"sha": {ref}, "since": {timestamp(list.since)}, "per_page": {fmt.Sprint(commitsPerPage)}, "page": {fmt.Sprint(list.pages + 1)}}
		if err := g.get(ctx, "/commits?"+q.Encode(), &page); err != nil {
			return false, err
		}
		for _, c := range page {
			list.has[c.SHA] = true
		}
		list.pages++
		list.done = len(page) < commitsPerPage
	}
	return list.has[commit], nil
}

// findRelease is the first release of a channel with the fix, or empty when none is out yet.
func (g *releaseWatch) findRelease(ctx context.Context, f fix, known []published, nightly bool, since int64) (string, error) {
	picked := stableNumber(f.fixedIn)
	for _, r := range known {
		if r.nightly() != nightly {
			continue
		}
		if nightly && r.tag == f.fixedIn || !nightly && picked > 0 && stableNumber(r.tag) >= picked {
			return r.tag, nil
		}
	}
	if !nightly && picked > 0 {
		return "", nil
	}
	for _, r := range known {
		// A nightly's name has whole minutes.
		if r.nightly() != nightly || r.at+60 < f.commitAt {
			continue
		}
		found, err := g.contains(ctx, r, f.commit, since)
		if err != nil {
			return "", err
		}
		if found {
			return r.tag, nil
		}
	}
	return "", nil
}

func (s *server) knownReleases(ctx context.Context) ([]published, error) {
	rows, err := s.db.QueryContext(ctx, "SELECT tag, commit_sha, name, at FROM releases ORDER BY at, tag")
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var known []published
	for rows.Next() {
		var r published
		if err := rows.Scan(&r.tag, &r.commit, &r.name, &r.at); err != nil {
			return nil, err
		}
		known = append(known, r)
	}
	return known, rows.Err()
}

// openFixes lists the problems whose fix is not known to be in both channels. The order is random, so one that needs a
// request in every round can't keep the others waiting.
func (s *server) openFixes(ctx context.Context) ([]fix, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT p.id, p.status_at, p.issue, p.fixed_in, coalesce(f.commit_sha,''), coalesce(f.commit_at,0),
	    coalesce(f.nightly,''), coalesce(f.stable,'') FROM problems p LEFT JOIN fixes f ON `+currentFix+`
	    WHERE p.status='fixed' AND (coalesce(f.nightly,'')='' OR coalesce(f.stable,'')='') ORDER BY random()`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var fixes []fix
	for rows.Next() {
		var f fix
		if err := rows.Scan(&f.problem, &f.statusAt, &f.issue, &f.fixedIn, &f.commit, &f.commitAt, &f.nightly, &f.stable); err != nil {
			return nil, err
		}
		fixes = append(fixes, f)
	}
	return fixes, rows.Err()
}

func (s *server) checkReleases(ctx context.Context, g *releaseWatch) error {
	g.left = githubRequests
	for tag, list := range g.commits {
		if !list.used {
			delete(g.commits, tag)
		}
		list.used = false
	}
	latest, err := g.releases(ctx)
	if err != nil {
		return err
	}
	if err := s.saveReleases(ctx, latest); err != nil {
		return err
	}
	known, err := s.knownReleases(ctx)
	if err != nil {
		return err
	}
	fixes, err := s.openFixes(ctx)
	if err != nil {
		return err
	}
	var failed error
	since := s.now().Unix()
	for i := range fixes {
		f := &fixes[i]
		if f.commit == "" && g.left > releaseRequests {
			commit, at, err := g.commitOf(ctx, *f, known)
			if err != nil {
				failed = err
				continue
			}
			f.commit, f.commitAt = commit, at
		}
		if f.commit != "" {
			since = min(since, f.commitAt)
		}
	}
	// A commit can be a little older than its merge.
	since -= 3600
	for _, f := range fixes {
		if f.commit == "" {
			continue
		}
		for _, channel := range []struct {
			nightly bool
			tag     *string
		}{{true, &f.nightly}, {false, &f.stable}} {
			if *channel.tag != "" {
				continue
			}
			if *channel.tag, err = g.findRelease(ctx, f, known, channel.nightly, since); err != nil {
				failed = err
			}
		}
		if err := s.saveFix(ctx, f, known); err != nil {
			return err
		}
	}
	if errors.Is(failed, errGitHubBusy) {
		return nil
	}
	return failed
}

func (s *server) saveReleases(ctx context.Context, latest []published) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.write(ctx, func(tx *sql.Tx) error {
		for _, r := range latest {
			// Each day has a nightly, also when nothing changed. A fix came with the first one of its commit.
			if _, err := tx.ExecContext(ctx, `INSERT INTO releases (tag, commit_sha, name, at) VALUES (?,?,?,?)
			    ON CONFLICT(tag) DO UPDATE SET name=excluded.name, at=excluded.at WHERE excluded.at<at`, r.tag, r.commit, r.name, r.at); err != nil {
				return err
			}
		}
		return nil
	})
}

// saveFix does nothing when a person changed the problem meanwhile. The next round looks at it again.
func (s *server) saveFix(ctx context.Context, f fix, known []published) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.write(ctx, func(tx *sql.Tx) error {
		result, err := tx.ExecContext(ctx, `INSERT INTO fixes (problem_id, status_at, issue, commit_sha, commit_at, nightly, stable)
		    SELECT id, status_at, issue, ?, ?, ?, ? FROM problems WHERE id=? AND status='fixed' AND status_at=? AND issue=? AND fixed_in=?
		    ON CONFLICT(problem_id) DO UPDATE SET status_at=excluded.status_at, issue=excluded.issue, commit_sha=excluded.commit_sha,
		    commit_at=excluded.commit_at, nightly=excluded.nightly, stable=excluded.stable`,
			f.commit, f.commitAt, f.nightly, f.stable, f.problem, f.statusAt, f.issue, f.fixedIn)
		if err != nil {
			return err
		}
		if n, err := result.RowsAffected(); err != nil || n == 0 || f.fixedIn != nextNightly || f.nightly == "" {
			return err
		}
		if _, err := tx.ExecContext(ctx, "UPDATE problems SET fixed_in=? WHERE id=?", f.nightly, f.problem); err != nil {
			return err
		}
		return s.knowBuild(ctx, tx, f.nightly)
	})
}

// knowBuild gives the dashboard the name and date of a build that no report has come from.
func (s *server) knowBuild(ctx context.Context, tx *sql.Tx, tag string) error {
	_, err := tx.ExecContext(ctx, `INSERT INTO builds (tag, commit_sha, channel, name, built_at, first_seen)
	    SELECT tag, commit_sha, iif(commit_sha='','stable','nightly'), name, at, ? FROM releases WHERE tag=?
	    ON CONFLICT(tag) DO UPDATE SET name=iif(name='',excluded.name,name), built_at=coalesce(built_at,excluded.built_at)`, s.now().Unix(), tag)
	return err
}

func (s *server) followReleases(ctx context.Context) {
	if s.githubAPI == "" {
		return
	}
	watch := &releaseWatch{base: s.githubAPI, commits: map[string]*commitList{}}
	for {
		if err := s.checkReleases(ctx, watch); err != nil && ctx.Err() == nil {
			log.Printf("could not look for new releases: %v", err)
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(releasesEvery):
		}
	}
}

// validGitHubAPI allows GitHub itself, and a loopback address for tests.
func validGitHubAPI(address string) bool {
	u, err := url.Parse(address)
	return err == nil && u.User == nil && u.RawQuery == "" && u.Fragment == "" && !strings.HasSuffix(u.Path, "/") &&
		(u.Scheme == "https" && u.Host == "api.github.com" || u.Scheme == "http" && loopback(u.Host))
}
