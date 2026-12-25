package main

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
	"time"
)

func (c *sender) stillHappens(build string) answer {
	c.t.Helper()
	return c.call("POST", "/v1/reports/"+c.id+"/still-happens", strings.NewReader(fmt.Sprintf(`{"build":%q}`, build)))
}

func TestPlayersNeverGetTheNote(t *testing.T) {
	s := startReleaseServer(t)
	c, problem := s.problemOf(failing(deviceLost))
	s.set(problem, `{"note":"SECRET note","title":"SECRET title","issue":"https://github.com/zortos293/lichii/issues/771"}`)
	s.api("PATCH", "/reports/"+c.id, `{"issue":"https://github.com/zortos293/lichii/issues/772"}`).want(200, "")
	log := captureLog(t)
	for status, want := range map[string]string{"new": "received", "investigating": "in_progress", "ignored": "closed", "fixed": "should_be_fixed"} {
		s.set(problem, fmt.Sprintf(`{"status":%q,"answer":" Turn off the mod. "}`, status))
		o := c.get().want(200, "").json()["outcome"].(map[string]any)
		if o["status"] != want || o["answer"] != "Turn off the mod." {
			t.Fatalf("%s: %v", status, o)
		}
		for _, a := range []answer{c.get(), c.stillHappens("build-1"), c.create(), c.complete()} {
			for _, secret := range []string{"SECRET", "771", "772", "Device loss", "problem"} {
				if bytes.Contains(a.raw, []byte(secret)) {
					t.Fatalf("the app gets %q: %s", secret, a.raw)
				}
			}
		}
	}
	if log.String() != "" {
		t.Fatalf("asking left log lines: %s", log)
	}
	other := *c
	other.key = newKey()
	other.get().want(404, "not_found")
	other.stillHappens("build-1").want(404, "not_found")
}

func TestAnswerForPlayers(t *testing.T) {
	s := startServer(t, testConfig(t.TempDir()))
	c, problem := s.problemOf(failing(deviceLost))
	if got := s.get(problem).(map[string]any); got["answer_at"] != nil || got["players"].(map[string]any)["status"] != "received" {
		t.Fatalf("without an answer: %v", got)
	}
	s.api("PATCH", problem, fmt.Sprintf(`{"answer":%q}`, strings.Repeat("é", 281))).want(400, "invalid_request")
	s.set(problem, fmt.Sprintf(`{"answer":%q}`, strings.Repeat("é", 280)))
	s.advance(time.Hour)
	s.set(problem, `{"answer":"`+strings.Repeat(" ", 300)+`Play in handheld mode."}`)
	s.advance(time.Hour)
	s.set(problem, `{"answer":"Play in handheld mode.","note":"x"}`)
	got := s.get(problem).(map[string]any)
	if got["answer_at"] != "2026-12-23T16:00:00Z" || got["players"].(map[string]any)["answer"] != "Play in handheld mode." {
		t.Fatalf("answer: %v", got)
	}
	s.set(problem, `{"answer":""}`)
	if got := s.get(problem, "answer_at"); got != nil {
		t.Fatalf("taken back, but published at %v", got)
	}
	if got := c.get().json()["outcome"].(map[string]any)["answer"]; got != "" {
		t.Fatalf("the app still gets %v", got)
	}
}

func TestStillHappens(t *testing.T) {
	s := startReleaseServer(t)
	now := hourOf(s.now())
	c, problem := s.problemOf(failing(deviceLost))
	s.github.nightly("nightly-2026-12-20", now-40)
	s.github.nightly("nightly", now-20)
	s.github.merged("12", now-30)
	for _, build := range []string{"", "dev-0123456789", "<b>", "next-nightly"} {
		c.stillHappens(build).want(400, "invalid_request")
	}
	c.stillHappens(nightlyAt(now-20)).want(200, "")
	c.wantOutcome("received - -")

	s.set(problem, `{"status":"fixed","fixed_in":"next-nightly","issue":"`+pullURL+`12"}`)
	c.stillHappens(nightlyAt(now-20)).want(200, "")
	c.wantOutcome("should_be_fixed - -")
	s.look()
	for _, build := range []string{nightlyAt(now - 40), "build-700"} {
		c.stillHappens(build).want(200, "")
		c.wantOutcome("should_be_fixed " + nightlyAt(now-20) + " -")
	}
	if got := c.stillHappens(nightlyAt(now-20)).want(200, "").json()["outcome"].(map[string]any); got["status"] != "not_fixed" ||
		got["reopened_in"].(map[string]any)["tag"] != nightlyAt(now-20) || got["reopened_in"].(map[string]any)["date"] == nil {
		t.Fatalf("still happens: %v", got)
	}
	if got := s.get(problem).(map[string]any); got["status"] != "new" || got["reopened_in"] != nightlyAt(now-20) {
		t.Fatalf("on the dashboard: %v", got)
	}
	// A nightly that the server hasn't seen yet is newer than the fix.
	s.set(problem, `{"status":"fixed","fixed_in":"`+nightlyAt(now-20)+`"}`)
	c.stillHappens(nightlyAt(now-1)).want(200, "")
	c.wantOutcome("not_fixed - -")
}

func TestOldDatabaseGetsAnswers(t *testing.T) {
	config := testConfig(t.TempDir())
	s := startServer(t, config)
	c, problem := s.problemOf(failing(deviceLost))
	s.set(problem, `{"status":"fixed","fixed_in":"next-nightly","note":"kept"}`)
	for _, query := range []string{"ALTER TABLE problems DROP COLUMN answer", "ALTER TABLE problems DROP COLUMN answer_at", "DROP TABLE fixes", "DROP TABLE releases"} {
		if _, err := s.db.Exec(query); err != nil {
			t.Fatal(err)
		}
	}
	s.stop()
	s = startServer(t, config)
	c.testServer = s
	c.wantOutcome("should_be_fixed - -")
	if got := s.get(problem).(map[string]any); got["note"] != "kept" || got["reports"] != 1.0 || got["fixed_in"] != "next-nightly" {
		t.Fatalf("after the update: %v", got)
	}
}

func TestStableWithoutTheFixDoesNotReopen(t *testing.T) {
	s := startReleaseServer(t)
	now := hourOf(s.now())
	_, problem := s.problemOf(failing(deviceLost))
	s.github.merged("12", now-30)
	s.github.nightly("nightly", now-20)
	from := func(tag, channel string) {
		date := fmt.Sprintf(`{"format":"lichii-bug-bundle","version":1,"parts":[],"build":{"date":%q}}`, hour(now-1).Format(time.RFC3339))
		s.submit(makeZIP(entry{"bundle.json", date}, entry{"README.md", "A guide."}, entry{currentLog, boot(program) + critical(deviceLost)}), all(inBuild(tag), set("build.channel", channel)))
	}
	s.set(problem, `{"status":"fixed","fixed_in":"next-nightly","issue":"`+pullURL+`12"}`)
	// Built after the nightly with the fix, from a branch that doesn't have it.
	s.github.build("build-798", now-40)
	s.look()
	from("build-798", "stable")
	if got := s.get(problem, "status"); got != "fixed" {
		t.Fatalf("a newer stable release without the fix made it %v", got)
	}
	s.github.build("build-799", now-10)
	s.look()
	from("build-800", "dev")
	if got := s.get(problem, "status"); got != "fixed" {
		t.Fatalf("a test build made it %v", got)
	}
	from("build-799", "stable")
	if got := s.get(problem).(map[string]any); got["status"] != "new" || got["reopened_in"] != "build-799" {
		t.Fatalf("a stable release with the fix: %v", got)
	}
}
