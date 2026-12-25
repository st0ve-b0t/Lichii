package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"
)

// github plays the part of GitHub's API that the server asks. Its branch has a commit for each hour of December 2026.
type github struct {
	t        *testing.T
	releases []map[string]any
	pulls    map[string]map[string]any
	stable   map[string]int
	asked    int
	down     bool
}

func hour(n int) time.Time    { return time.Date(2026, 12, 1, n, 0, 0, 0, time.UTC) }
func commitAt(n int) string   { return fmt.Sprintf("%010x%030d", n+1, 0) }
func nightlyAt(n int) string  { return "nightly-" + commitAt(n)[:10] }
func hourOf(at time.Time) int { return int(at.Sub(hour(0)) / time.Hour) }

func (g *github) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	g.asked++
	q := r.URL.Query()
	var found any
	switch number, isPull := strings.CutPrefix(r.URL.Path, "/pulls/"); {
	case g.down:
		w.WriteHeader(http.StatusForbidden)
		return
	case r.URL.Path == "/releases":
		found = g.releases
	case isPull && g.pulls[number] != nil:
		found = g.pulls[number]
	case r.URL.Path == "/commits":
		head := hourOf(time.Date(2026, 12, 31, 0, 0, 0, 0, time.UTC))
		if sha := q.Get("sha"); g.stable[sha] != 0 {
			head = g.stable[sha]
		} else if sha != releaseBranch {
			n, err := strconv.ParseInt(sha[:min(10, len(sha))], 16, 64)
			if err != nil {
				g.t.Errorf("asked about %q", sha)
			}
			head = int(n) - 1
		}
		if until, err := time.Parse(time.RFC3339, q.Get("until")); err == nil {
			head = min(head, hourOf(until))
		}
		oldest := 0
		if since, err := time.Parse(time.RFC3339, q.Get("since")); err == nil {
			oldest = max(0, hourOf(since.Add(time.Hour-1)))
		}
		size, _ := strconv.Atoi(q.Get("per_page"))
		page := 1
		if q.Get("page") != "" {
			page, _ = strconv.Atoi(q.Get("page"))
		}
		list := []any{}
		for n := head - (page-1)*size; n >= oldest && len(list) < size; n-- {
			list = append(list, map[string]any{"sha": commitAt(n), "commit": map[string]any{"committer": map[string]any{"date": hour(n)}}})
		}
		found = list
	default:
		w.WriteHeader(http.StatusNotFound)
		return
	}
	if err := json.NewEncoder(w).Encode(found); err != nil {
		g.t.Error(err)
	}
}

// nightly publishes a build of commit n, two hours after it. The release's own date is that of the day's first build.
func (g *github) nightly(tag string, n int) {
	built := hour(n + 2)
	g.releases = append(g.releases, map[string]any{"tag_name": tag, "name": built.Format(nightlyName), "body": "Built from " + commitAt(n) + ".",
		"published_at": built.Truncate(24 * time.Hour), "assets": []any{map[string]any{"name": "lichii.zip"}}})
}

func (g *github) build(tag string, n int) {
	g.stable[tag] = n
	g.releases = append(g.releases, map[string]any{"tag_name": tag, "name": "Lichii " + tag, "body": "Fixes.", "published_at": hour(n + 1),
		"assets": []any{map[string]any{"name": "lichii.zip"}}})
}

func (g *github) merged(number string, n int) {
	g.pulls[number] = map[string]any{"state": "closed", "merged_at": hour(n), "merge_commit_sha": commitAt(n), "base": map[string]any{"ref": releaseBranch}}
}

type releaseServer struct {
	*testServer
	github *github
	watch  *releaseWatch
}

func startReleaseServer(t *testing.T) *releaseServer {
	t.Helper()
	captureLog(t)
	g := &github{t: t, pulls: map[string]map[string]any{}, stable: map[string]int{}}
	web := httptest.NewServer(g)
	t.Cleanup(web.Close)
	return &releaseServer{startServer(t, testConfig(t.TempDir())), g, &releaseWatch{base: web.URL, commits: map[string]*commitList{}}}
}

func (s *releaseServer) look() {
	s.t.Helper()
	before := s.github.asked
	if err := s.checkReleases(s.t.Context(), s.watch); err != nil {
		s.t.Fatal(err)
	}
	if n := s.github.asked - before; n > githubRequests {
		s.t.Fatalf("%d requests in one round", n)
	}
}

func (s *testServer) set(problem, body string) {
	s.t.Helper()
	s.api("PATCH", problem, body).want(200, "")
}

// problemOf sends a report from build-1 and gives its sender and its problem's path.
func (s *testServer) problemOf(data []byte) (*sender, string) {
	s.t.Helper()
	c := s.sender(data)
	inBuild("build-1")(c.body)
	c.sendAll()
	s.readAll()
	return c, fmt.Sprintf("/problems/%v", s.get("/reports/"+c.id, "problem_id"))
}

// outcome is what the app gets, as "status nightly stable".
func (c *sender) outcome() string {
	c.t.Helper()
	o := c.get().want(200, "").json()["outcome"].(map[string]any)
	tag := func(name string) string {
		if o[name] == nil {
			return "-"
		}
		return o[name].(map[string]any)["tag"].(string)
	}
	return fmt.Sprintf("%v %s %s", o["status"], tag("nightly"), tag("stable"))
}

func (c *sender) wantOutcome(want string) {
	c.t.Helper()
	if got := c.outcome(); got != want {
		c.t.Fatalf("the app gets %q, want %q", got, want)
	}
}

const pullURL = "https://github.com/zortos293/lichii/pull/"

func TestFixIsFoundInReleases(t *testing.T) {
	s := startReleaseServer(t)
	c, problem := s.problemOf(failing(deviceLost))
	now := hourOf(s.now())
	s.github.build("build-700", now-60)
	s.github.nightly("nightly", now-40)
	s.github.merged("12", now-30)
	s.set(problem, `{"status":"fixed","fixed_in":"next-nightly","issue":"`+pullURL+`12"}`)
	c.wantOutcome("should_be_fixed - -")
	s.look()
	c.wantOutcome("should_be_fixed - -")

	// GitHub keeps one moving nightly. The one from before it is archived under its date.
	s.github.releases = nil
	s.github.build("build-700", now-60)
	s.github.nightly("nightly-2026-12-21", now-40)
	s.github.nightly("nightly", now-20)
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now-20) + " -")
	if got := s.get(problem, "fixed_in"); got != nightlyAt(now-20) {
		t.Fatalf("the dashboard says fixed in %v", got)
	}
	o := c.get().json()["outcome"].(map[string]any)["nightly"].(map[string]any)
	if o["date"] != timestamp(hour(now-18).Unix()) {
		t.Fatalf("nightly: %v", o)
	}

	// A newer nightly has the fix too, but the first one stays the answer.
	s.github.nightly("nightly-2026-12-22", now-10)
	s.github.build("build-710", now-31)
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now-20) + " -")
	s.github.build("build-720", now-5)
	s.github.build("build-730", now-4)
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now-20) + " build-720")
	asked := s.github.asked
	s.look()
	if s.github.asked != asked+1 {
		t.Fatalf("%d requests although nothing is open", s.github.asked-asked)
	}
}

func TestFixWithoutAPullRequest(t *testing.T) {
	s := startReleaseServer(t)
	now := hourOf(s.now())
	c, problem := s.problemOf(failing(deviceLost))
	s.github.nightly("nightly-2026-12-22", now-10)
	s.github.pulls["13"] = map[string]any{"state": "open", "merged_at": nil, "base": map[string]any{"ref": releaseBranch}}

	// An open pull request is in no release, so nothing is claimed.
	s.set(problem, `{"status":"fixed","fixed_in":"next-nightly","issue":"`+pullURL+`13"}`)
	s.advance(3 * time.Hour)
	s.github.nightly("nightly", now)
	s.look()
	c.wantOutcome("should_be_fixed - -")

	// Without one, the first nightly built from nx2 as it was when a person said fixed. The link is an issue here.
	s.advance(time.Hour)
	s.set(problem, `{"status":"fixed","fixed_in":"next-nightly","issue":"https://github.com/zortos293/lichii/issues/14"}`)
	s.look()
	c.wantOutcome("should_be_fixed - -")
	s.github.nightly("nightly-2026-12-24", now+5)
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now+5) + " -")

	// A build that a person picks is taken as it is.
	s.advance(time.Minute)
	s.set(problem, `{"status":"fixed","fixed_in":"`+nightlyAt(now)+`"}`)
	c.wantOutcome("should_be_fixed " + nightlyAt(now) + " -")
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now) + " -")
	s.advance(time.Minute)
	s.set(problem, `{"status":"fixed","fixed_in":"build-9"}`)
	s.github.build("build-8", now-20)
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now+5) + " -")
	s.github.build("build-9", now-15)
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now+5) + " build-9")
}

func TestFixOlderThanTheReports(t *testing.T) {
	s := startReleaseServer(t)
	s.retention = 24 * time.Hour
	now := hourOf(s.now())
	c, problem := s.problemOf(failing(deviceLost))
	s.github.merged("12", now-72)
	s.github.nightly("nightly", now-70)
	s.set(problem, `{"status":"fixed","fixed_in":"next-nightly","issue":"`+pullURL+`12"}`)
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now-70) + " -")
	s.github.build("build-800", now-2)
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now-70) + " build-800")
}

func TestFixFarBackInARelease(t *testing.T) {
	s := startReleaseServer(t)
	c, problem := s.problemOf(failing(deviceLost))
	s.github.merged("12", 10)
	s.set(problem, `{"status":"fixed","fixed_in":"next-nightly","issue":"`+pullURL+`12"}`)
	s.github.build("build-800", 1500)
	s.look()
	c.wantOutcome("should_be_fixed - -")
	s.look()
	c.wantOutcome("should_be_fixed - build-800")
}

func TestOpenPullRequestsLeaveRoomForReleases(t *testing.T) {
	s := startReleaseServer(t)
	now := hourOf(s.now())
	c, problem := s.problemOf(failing(deviceLost))
	s.github.merged("12", now-30)
	s.set(problem, `{"status":"fixed","fixed_in":"next-nightly","issue":"`+pullURL+`12"}`)
	s.look()
	for n := range 2 * githubRequests {
		number := fmt.Sprint(100 + n)
		s.github.pulls[number] = map[string]any{"state": "open", "merged_at": nil, "base": map[string]any{"ref": releaseBranch}}
		_, other := s.problemOf(failing(strings.ReplaceAll(deviceLost, "vk_scheduler", "vk_file_"+string(rune('a'+n)))))
		if other == problem {
			t.Fatal("not a problem of its own")
		}
		s.set(other, `{"status":"fixed","fixed_in":"next-nightly","issue":"`+pullURL+number+`"}`)
	}
	s.github.nightly("nightly", now-20)
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now-20) + " -")
}

func TestGitHubTrouble(t *testing.T) {
	s := startReleaseServer(t)
	now := hourOf(s.now())
	c, problem := s.problemOf(failing(deviceLost))
	s.github.merged("12", now-30)
	s.github.nightly("nightly", now-20)
	s.set(problem, `{"status":"fixed","fixed_in":"next-nightly","issue":"`+pullURL+`12"}`)
	s.github.down = true
	if err := s.checkReleases(t.Context(), s.watch); err == nil {
		t.Fatal("a refused request is no error")
	}
	c.wantOutcome("should_be_fixed - -")
	s.github.down = false
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now-20) + " -")

	// Drafts, releases without files and other tags are not builds.
	releases := s.github.releases
	s.github.releases = nil
	s.github.build("build-800", now-1)
	s.github.releases[0]["draft"] = true
	s.github.build("build-801", now-1)
	s.github.releases[1]["assets"] = []any{}
	s.github.build("v1.0", now-1)
	s.github.releases = append(s.github.releases, releases...)
	s.look()
	c.wantOutcome("should_be_fixed " + nightlyAt(now-20) + " -")
}
