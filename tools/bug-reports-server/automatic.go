package main

import (
	"bytes"
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"time"
)

// An automatic report is one small request without a ZIP. Lichii builds it from a fixed list of fields, and this file
// refuses everything else, so neither side can start sending text that a player, a folder or another program wrote.

const (
	maxAutomaticBytes  = 16 << 10
	maxAutomaticFrames = 64
	kindCrash          = "crash"
	kindLaunchFailed   = "launch_failed"
	// guestModule stands for the game's own code, which has no module in Lichii's process.
	guestModule = "guest"

	maxMemoryMiB = 16 << 20
	maxCards     = 64
	// The two sizes that stay the same on a PC are rounded, so that they can't tell it from others.
	limitStepMiB     = 1024
	availableStepMiB = 128
)

type automaticReport struct {
	Schema int    `json:"schema"`
	Kind   string `json:"kind"`
	// Day has no time, so reports of one evening can't be put in order.
	Day   string `json:"day"`
	Build struct {
		Tag     string `json:"tag"`
		Commit  string `json:"commit"`
		Channel string `json:"channel"`
		// ID matches the frames to symbols: a commit has several builds.
		ID string `json:"id"`
	} `json:"build"`
	Platform struct {
		OS      string `json:"os"`
		Version string `json:"os_version"`
		Arch    string `json:"arch"`
	} `json:"platform"`
	Game *struct {
		ProgramID string `json:"program_id"`
		Version   string `json:"version"`
	} `json:"game"`
	State    string `json:"state"`
	Hardware struct {
		CPU       string `json:"cpu"`
		MemoryGiB int    `json:"memory_gib"`
		GPU       string `json:"gpu"`
		Driver    string `json:"gpu_driver"`
		API       string `json:"gpu_api"`
	} `json:"hardware"`
	Failure struct {
		// Code is an exception, a signal, or a launch result.
		Code string `json:"code"`
		// Where is a source file of Lichii.
		Where  string  `json:"where"`
		Thread string  `json:"thread"`
		Frames []frame `json:"frames"`
	} `json:"failure"`
	Settings map[string]any `json:"settings"`
	// Memory and GraphicsStart are missing in reports from older builds, as is any number a system doesn't tell.
	Memory        *automaticMemory `json:"memory"`
	GraphicsStart *graphicsStart   `json:"graphics_start"`
}

type automaticMemory struct {
	// PC memory is RAM and page file together.
	PCLimitMiB  *int64 `json:"pc_limit_mib,omitempty"`
	PCLeftMiB   *int64 `json:"pc_left_mib,omitempty"`
	PCLichiiMiB *int64 `json:"pc_lichii_mib,omitempty"`
	// GraphicsAvailableMiB is all that Lichii may use, with what it already uses.
	GraphicsUsedMiB      *int64 `json:"graphics_used_mib,omitempty"`
	GraphicsAvailableMiB *int64 `json:"graphics_available_mib,omitempty"`
	// The request that was refused, by the memory it was for.
	RefusedPCKiB       *int64 `json:"refused_pc_kib,omitempty"`
	RefusedGraphicsKiB *int64 `json:"refused_graphics_kib,omitempty"`
}

// graphicsStart is why the graphics driver could not start.
type graphicsStart struct {
	// Error is the name of a VkResult.
	Error string `json:"error,omitempty"`
	Cards *int64 `json:"cards,omitempty"`
}

func (m *automaticMemory) valid() bool {
	in := func(value *int64, limit, step int64) bool {
		return value == nil || (*value >= 0 && *value <= limit && *value%step == 0)
	}
	return in(m.PCLimitMiB, maxMemoryMiB, limitStepMiB) && in(m.PCLeftMiB, maxMemoryMiB, 1) && in(m.PCLichiiMiB, maxMemoryMiB, 1) &&
		in(m.GraphicsUsedMiB, maxMemoryMiB, 1) && in(m.GraphicsAvailableMiB, maxMemoryMiB, availableStepMiB) &&
		in(m.RefusedPCKiB, maxMemoryMiB<<10, 1) && in(m.RefusedGraphicsKiB, maxMemoryMiB<<10, 1)
}

var (
	automaticTag     = regexp.MustCompile(`^(build-[1-9][0-9]{0,8}|nightly-[0-9a-f]{10})$`)
	automaticCommit  = regexp.MustCompile(`^[0-9a-f]{10,40}$`)
	automaticBuildID = regexp.MustCompile(`^([0-9a-f]{32,40})?$`)
	retailPattern    = regexp.MustCompile(`^0[14]00[0-9A-F]{12}$`)
	versionPattern   = regexp.MustCompile(`^([0-9]{1,5}(\.[0-9]{1,5}){0,3})?$`)
	systemPattern    = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}$`)
	hardwarePattern  = regexp.MustCompile(`^([A-Za-z0-9][A-Za-z0-9 ()/.,+_-]{0,99})?$`)
	codePattern      = regexp.MustCompile(`^(0x[0-9a-f]{8}|SIG[A-Z]{2,6}|abort\(\)|CRT invalid-parameter failure|[a-z][a-z_]{0,39}|)$`)
	wherePattern     = regexp.MustCompile(`^([a-z0-9_]{1,60}\.(cpp|h))?$`)
	threadName       = regexp.MustCompile(`^[A-Za-z0-9_:.]{0,40}$`)
	modulePattern    = regexp.MustCompile(`^[A-Za-z0-9_.+-]{1,40}$`)
	offsetPattern    = regexp.MustCompile(`^0x[0-9a-f]{1,16}$`)
	settingName      = regexp.MustCompile(`^[a-z][a-z0-9_]{0,63}$`)
	vulkanError      = regexp.MustCompile(`^(VK_(ERROR_[A-Z0-9]+(_[A-Z0-9]+){0,9}|INCOMPLETE|NOT_READY|TIMEOUT))?$`)
)

func parseAutomatic(raw []byte) (automaticReport, error) {
	var a automaticReport
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	decoder.UseNumber()
	if err := decoder.Decode(&a); err != nil || decoder.More() {
		return a, invalid("the body is not a valid automatic report")
	}
	_, dayErr := time.Parse(time.DateOnly, a.Day)
	f := a.Failure
	switch {
	case a.Schema != 1:
		return a, invalid("schema must be 1")
	case !slices.Contains([]string{kindCrash, "device_lost", "out_of_memory", kindLaunchFailed}, a.Kind):
		return a, invalid("kind is unknown")
	case dayErr != nil:
		return a, invalid("day must be a date")
	case !automaticTag.MatchString(a.Build.Tag) || !automaticCommit.MatchString(a.Build.Commit) || !automaticBuildID.MatchString(a.Build.ID) ||
		a.Build.Channel != map[bool]string{true: "stable", false: "nightly"}[strings.HasPrefix(a.Build.Tag, "build-")]:
		return a, invalid("only published builds send automatic reports")
	case !slices.Contains([]string{"windows", "linux", "macos"}, a.Platform.OS):
		return a, invalid("platform.os is unknown")
	case !slices.Contains([]string{"x86_64", "arm64", "riscv64", "loongarch64"}, a.Platform.Arch):
		return a, invalid("platform.arch is unknown")
	case !systemPattern.MatchString(a.Platform.Version):
		return a, invalid("platform.os_version is not a system")
	case a.Game != nil && (!retailPattern.MatchString(a.Game.ProgramID) || !versionPattern.MatchString(a.Game.Version)):
		return a, invalid("game is not a published game")
	case !slices.Contains([]string{"menu", "loading", "running"}, a.State):
		return a, invalid("state is unknown")
	case !hardwarePattern.MatchString(a.Hardware.CPU) || !hardwarePattern.MatchString(a.Hardware.GPU) ||
		!versionPattern.MatchString(a.Hardware.Driver) || !versionPattern.MatchString(a.Hardware.API) ||
		a.Hardware.MemoryGiB < 0 || a.Hardware.MemoryGiB > 1024:
		return a, invalid("hardware has an unknown form")
	case !codePattern.MatchString(f.Code) || !wherePattern.MatchString(f.Where) || !threadName.MatchString(f.Thread) || len(f.Frames) > maxAutomaticFrames:
		return a, invalid("failure has an unknown form")
	case a.Kind == kindCrash && (f.Code == "" || len(f.Frames) == 0):
		return a, invalid("a crash needs a code and frames")
	case a.Kind == kindLaunchFailed && f.Code == "":
		return a, invalid("a failed launch needs a code")
	case len(a.Settings) > maxSettings:
		return a, invalid("too many settings")
	case a.Memory != nil && !a.Memory.valid():
		return a, invalid("memory has an unknown form")
	case a.GraphicsStart != nil && (a.Kind != kindLaunchFailed || f.Code != "video_core"):
		return a, invalid("only a graphics driver that could not start has graphics_start")
	case a.GraphicsStart != nil && (len(a.GraphicsStart.Error) > 80 || !vulkanError.MatchString(a.GraphicsStart.Error) ||
		(a.GraphicsStart.Cards != nil && (*a.GraphicsStart.Cards < 0 || *a.GraphicsStart.Cards > maxCards))):
		return a, invalid("graphics_start has an unknown form")
	}
	for _, at := range f.Frames {
		if !modulePattern.MatchString(at.Module) || !offsetPattern.MatchString(at.Offset) {
			return a, invalid("a frame has an unknown form")
		}
	}
	for name, value := range a.Settings {
		number, isNumber := value.(json.Number)
		_, isSwitch := value.(bool)
		// A number too large for a float64 could be stored, but not read again.
		_, err := number.Float64()
		if !settingName.MatchString(name) || !(isSwitch || (isNumber && len(number) <= 24 && err == nil)) {
			return a, invalid("a setting must be a switch or a number")
		}
	}
	return a, nil
}

var launchFailures = map[string]string{
	"video_core":   "The graphics driver could not start",
	"memory":       "Not enough memory to start the game",
	"system_files": "Lichii's system files could not be read",
	"shared_font":  "The system font could not be read",
}

// breakage puts the failure in the form a log gives it, so that both kinds of report land in the same problem.
func (a automaticReport) breakage() *breakage {
	f := a.Failure
	b := &breakage{Kind: a.Kind, Thread: f.Thread, Frames: append([]frame{}, f.Frames...)}
	switch a.Kind {
	case kindCrash:
		b.Key, b.Title = f.Code, "Crash: "+f.Code
		if top := f.Frames[0]; top.Module == guestModule {
			b.Key, b.Title = guestModule, "Crash in the game's code"
		} else if f.Code != "SIGABRT" && !strings.HasSuffix(f.Code, "()") && !strings.HasPrefix(f.Code, "CRT ") {
			b.Key = top.Module + "+" + top.Offset
			b.Title = "Crash at " + b.Key
		}
		b.Line = fmt.Sprintf("Crash %s at %s+%s", f.Code, f.Frames[0].Module, f.Frames[0].Offset)
	case "device_lost":
		b.Key, b.Title = f.Where, "Graphics driver lost the device in "+cmp.Or(f.Where, "an unknown place")
		b.Line = b.Title
	case "out_of_memory":
		b.Title = "Graphics driver ran out of memory"
		b.Line = b.Title
	case kindLaunchFailed:
		b.Key, b.Title = f.Code, cmp.Or(launchFailures[f.Code], "The game did not start")
		b.Line = b.Title + " (" + f.Code + ")"
	}
	return b
}

// fingerprint is the log's one where the log has one. A crash without a frame of Lichii's own still groups, by its code
// and top frame: nobody can put an automatic report in a problem from its description.
func (a automaticReport) fingerprint(b *breakage, program string) string {
	skipped := 0
	if a.Platform.OS == "windows" {
		skipped = handlerFrames
	}
	return cmp.Or(b.fingerprint(program, skipped), program+"|"+b.Kind+"|"+b.Key+"|")
}

func (s *server) createAutomatic(w http.ResponseWriter, r *http.Request) error {
	key, err := reportKey(w, r)
	if err != nil {
		return err
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, maxAutomaticBytes+1))
	if err != nil {
		return errBodyLost
	}
	if len(raw) > maxAutomaticBytes {
		return invalid("the request is larger than 16 KiB")
	}
	a, err := parseAutomatic(raw)
	if err != nil {
		return err
	}
	ctx := context.WithoutCancel(r.Context())
	s.mu.Lock()
	defer s.mu.Unlock()
	digest := digestOf(raw)
	u, _, err := s.findUpload(ctx, "key_sha=?", key)
	if err == nil {
		if u.sha256 != digest {
			return &failure{status: 409, code: "key_reused", message: "this key belongs to another report"}
		}
		return s.replyProgress(ctx, w, 200, u)
	}
	if err != errNotFound {
		return err
	}
	if s.paused || s.automaticDaily == 0 {
		return &failure{status: 503, code: "not_accepting", message: "automatic reports are paused", retry: time.Hour}
	}
	now := s.now()
	sender := s.automaticLimits.sender(r)
	if err := s.automaticLimits.check(sender, now); err != nil {
		return err
	}
	midnight := now.UTC().Truncate(24 * time.Hour)
	var today int
	if err := s.db.QueryRowContext(ctx, "SELECT count(*) FROM reports WHERE registered_at>=? AND kind<>'manual'", midnight.Unix()).Scan(&today); err != nil {
		return err
	}
	if today >= s.automaticDaily {
		return &failure{status: 503, code: "not_accepting", message: "today's limit is reached", retry: midnight.Add(24 * time.Hour).Sub(now)}
	}
	free, err := s.free()
	if err != nil {
		return err
	}
	if free < s.minFree {
		return errStorageFull
	}
	u = upload{id: newReportID(), state: "received", sha256: digest, expiry: now.Add(s.retention).Unix()}
	if err := s.write(ctx, func(tx *sql.Tx) error { return s.saveAutomatic(ctx, tx, u, key, a, now) }); err != nil {
		return err
	}
	s.automaticLimits.add(sender, "", now)
	log.Printf("%s: automatic report", u.id)
	return s.replyProgress(ctx, w, 201, u)
}

func (s *server) saveAutomatic(ctx context.Context, tx *sql.Tx, u upload, key string, a automaticReport, now time.Time) error {
	day, _ := time.Parse(time.DateOnly, a.Day)
	found := a.breakage()
	var program, version string
	if a.Game != nil {
		program, version = a.Game.ProgramID, a.Game.Version
	}
	raw, err := json.Marshal(summary{Automatic: &automaticDigest{Breakage: found, BuildID: a.Build.ID, Code: a.Failure.Code, CPU: a.Hardware.CPU,
		MemoryGiB: a.Hardware.MemoryGiB, Settings: a.Settings, automaticNumbers: automaticNumbers{a.Memory, a.GraphicsStart}}})
	if err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, `INSERT INTO reports (id, key_sha, state, kind, created_at, registered_at, received_at, expires_at,
	    description, build_tag, build_commit, build_channel, os, os_version, arch, program_id, game_version, game_title,
	    switch2, gpu_name, gpu_vendor, gpu_driver, gpu_api, game_state, bytes, sha256, part_bytes, summary)
	    VALUES (?,?,'received',?,?,?,?,?,'',?,?,?,?,?,?,?,?,'',?,?,?,?,?,?,0,?,0,?)`, u.id, key, a.Kind, day.Unix(), now.Unix(), now.Unix(), u.expiry,
		a.Build.Tag, a.Build.Commit, a.Build.Channel, a.Platform.OS, a.Platform.Version, a.Platform.Arch, program, version,
		strings.HasPrefix(program, "04"), a.Hardware.GPU, gpuVendor(a.Hardware.GPU), a.Hardware.Driver, a.Hardware.API, a.State, u.sha256,
		string(raw)); err != nil {
		return err
	}
	if _, err := tx.ExecContext(ctx, "INSERT INTO builds (tag, commit_sha, channel, first_seen) VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
		a.Build.Tag, a.Build.Commit, a.Build.Channel, now.Unix()); err != nil {
		return err
	}
	reason := "Same game and same failure in automatic reports: " + found.Title
	return s.join(ctx, tx, u.id, a.Build.Tag, &match{a.fingerprint(found, program), found.Kind, found.Title, reason, byAutomatic, found.Line})
}
