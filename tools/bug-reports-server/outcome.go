package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"io"
	"net/http"
)

// What a player can see of a report with its key. This file is the only way from a problem to the upload port, and it
// never reads the note, the title or anything else a maintainer writes for other maintainers.

const (
	outcomeReceived   = "received"
	outcomeInProgress = "in_progress"
	outcomeFixed      = "should_be_fixed"
	outcomeNotFixed   = "not_fixed"
	outcomeClosed     = "closed"

	maxAnswer          = 280
	maxStillHappensLen = 1 << 10
)

type outcomeBuild struct {
	Tag  string  `json:"tag"`
	Date *string `json:"date"`
}

type outcome struct {
	Status string `json:"status"`
	Answer string `json:"answer"`
	// Nightly and Stable are the first releases with the fix, or null while there is none.
	Nightly    *outcomeBuild `json:"nightly"`
	Stable     *outcomeBuild `json:"stable"`
	ReopenedIn *outcomeBuild `json:"reopened_in"`

	nightlyAt int64
}

// currentFix joins a problem with what is known about its fix. A new status or link makes that out of date.
const currentFix = "f.problem_id=p.id AND f.status_at=p.status_at AND f.issue=p.issue"

const (
	outcomeColumns = "p.status, p.answer, p.reopened_in, back.at, night.tag, night.at, stable.tag, stable.at"
	outcomeJoins   = " LEFT JOIN fixes f ON " + currentFix + `
	    LEFT JOIN releases back ON back.tag=p.reopened_in
	    LEFT JOIN releases night ON night.commit_sha<>'' AND night.tag=coalesce(nullif(f.nightly,''), p.fixed_in)
	    LEFT JOIN releases stable ON stable.commit_sha='' AND stable.tag=coalesce(nullif(f.stable,''), p.fixed_in)`
)

// outcomeRow is what outcomeColumns gives, in the same order.
type outcomeRow struct {
	status, answer, reopenedIn      string
	reopenedAt, nightlyAt, stableAt sql.NullInt64
	nightly, stable                 sql.NullString
}

func (r *outcomeRow) fields() []any {
	return []any{&r.status, &r.answer, &r.reopenedIn, &r.reopenedAt, &r.nightly, &r.nightlyAt, &r.stable, &r.stableAt}
}

func (r *outcomeRow) outcome() outcome {
	build := func(tag string, at sql.NullInt64) *outcomeBuild {
		b := &outcomeBuild{Tag: tag}
		if at.Valid {
			date := timestamp(at.Int64)
			b.Date = &date
		}
		return b
	}
	o := outcome{Status: map[string]string{"investigating": outcomeInProgress, "fixed": outcomeFixed, "ignored": outcomeClosed}[r.status], Answer: r.answer}
	switch {
	case r.status == "new" && r.reopenedIn != "":
		o.Status = outcomeNotFixed
		// The tag of a report's build can be anything its sender wrote.
		if automaticTag.MatchString(r.reopenedIn) {
			o.ReopenedIn = build(r.reopenedIn, r.reopenedAt)
		}
	case o.Status == "":
		o.Status = outcomeReceived
	case r.status == "fixed":
		if r.nightly.Valid {
			o.Nightly, o.nightlyAt = build(r.nightly.String, r.nightlyAt), r.nightlyAt.Int64
		}
		if r.stable.Valid {
			o.Stable = build(r.stable.String, r.stableAt)
		}
	}
	return o
}

type rowQuerier interface {
	QueryRowContext(context.Context, string, ...any) *sql.Row
}

// reportOutcome also gives the problem of a report, or 0 when it is in none.
func reportOutcome(ctx context.Context, db rowQuerier, id string) (outcome, int64, error) {
	var row outcomeRow
	var problem int64
	err := db.QueryRowContext(ctx, "SELECT "+outcomeColumns+", p.id FROM reports r JOIN problems p ON p.id=r.problem_id"+outcomeJoins+" WHERE r.id=?", id).
		Scan(append(row.fields(), &problem)...)
	if err == sql.ErrNoRows {
		return outcome{Status: outcomeReceived}, 0, nil
	}
	return row.outcome(), problem, err
}

// has reports whether a player's build should have the fix. A nightly that the server doesn't know counts as one that
// does, because the app has checked it too.
func (o outcome) has(ctx context.Context, db rowQuerier, tag string) (bool, error) {
	if number := stableNumber(tag); number > 0 {
		return o.Stable != nil && number >= stableNumber(o.Stable.Tag), nil
	}
	if o.Nightly == nil || o.Nightly.Tag == tag {
		return o.Nightly != nil, nil
	}
	var at int64
	err := db.QueryRowContext(ctx, "SELECT at FROM releases WHERE tag=?", tag).Scan(&at)
	if err == sql.ErrNoRows {
		return true, nil
	}
	return at >= o.nightlyAt, err
}

func (s *server) replyOutcome(ctx context.Context, w http.ResponseWriter, u upload) error {
	body, err := s.progressOf(ctx, u)
	if err != nil {
		return err
	}
	if body["outcome"], _, err = reportOutcome(ctx, s.db, u.id); err != nil {
		return err
	}
	reply(w, 200, body)
	return nil
}

// stillHappens opens a fixed problem again, like a matching automatic report from a build with the fix. Any other
// problem stays as it is, so a repeated or late request does no harm.
func (s *server) stillHappens(w http.ResponseWriter, r *http.Request) error {
	key, err := reportKey(w, r)
	if err != nil {
		return err
	}
	var body struct {
		Build string `json:"build"`
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, maxStillHappensLen))
	if err != nil {
		return errBodyLost
	}
	if json.Unmarshal(raw, &body) != nil || !automaticTag.MatchString(body.Build) {
		return invalid("build must be the tag of a published build")
	}
	ctx := context.WithoutCancel(r.Context())
	s.mu.Lock()
	defer s.mu.Unlock()
	u, err := s.authorize(ctx, r.PathValue("id"), key)
	if err != nil {
		return err
	}
	if err := s.write(ctx, func(tx *sql.Tx) error {
		o, problem, err := reportOutcome(ctx, tx, u.id)
		if err != nil || o.Status != outcomeFixed {
			return err
		}
		if has, err := o.has(ctx, tx, body.Build); err != nil || !has {
			return err
		}
		if err := s.knowBuild(ctx, tx, body.Build); err != nil {
			return err
		}
		return s.openAgain(ctx, tx, problem, body.Build)
	}); err != nil {
		return err
	}
	return s.replyOutcome(ctx, w, u)
}
