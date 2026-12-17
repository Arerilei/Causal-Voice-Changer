using System.Diagnostics;
using System.Text.Json.Nodes;
using CausalVC.Realtime.Engine;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace CausalVC.Realtime.Ui.Pages;

/// Search, models grouped by voice, rename and delete (library.rs).
public sealed class LibraryPage : PageBase
{
    readonly AutoSuggestBox _search = new() { PlaceholderText = S.LibrarySearch, QueryIcon = new SymbolIcon(Symbol.Find) };
    readonly ComboBox _sort = new() { ItemsSource = new[] { S.LibrarySortName, S.LibrarySortNewest }, SelectedIndex = 0 };
    readonly TextBlock _count = Build.Caption("");
    readonly StackPanel _groups = new() { Spacing = 4 };
    /// Why the Library is flagged in the navigation: which voices could be improved, and where to look.
    readonly InfoBar _attention = new() { Severity = InfoBarSeverity.Warning, IsClosable = false };  // amber, like the badge
    string _rendered = "";
    bool _upgradeOpen;  // one ContentDialog at a time: a second ShowAsync throws
    /// Rows (voice headers and checkpoints) built at first, and added each time the page nears its end, so a
    /// library of hundreds of checkpoints opens at once.
    const int RowsStep = 60;
    const double LoadMoreWithin = 800;
    /// Narrower than this, the search box can't show its text beside its icon.
    const double SearchMinWidth = 220;
    /// Voices showing their checkpoints; null until the user opens or closes one: then only the voice in use.
    HashSet<string>? _open;
    /// The same while searching: null opens every voice the search finds; cleared by each new search.
    HashSet<string>? _searchOpen;
    int _limit = RowsStep;
    bool _more;
    /// Where the last build stopped, so more rows are appended (not rebuilt: that would lose focus and scroll).
    List<(string Voice, List<Model> Models)> _shown = [];
    int _nextGroup, _nextModel;
    /// The open voice whose checkpoints are being built (its header is already there), or null.
    SettingsSection? _openSection;
    Button? _moreButton;
    string _query = "";
    string? _convertingWith;

    public LibraryPage(IHost host) : base(host)
    {
        _search.TextChanged += (_, _) => { _limit = RowsStep; _searchOpen = null; Render(keepScroll: false); };
        _sort.SelectionChanged += (_, _) => { _limit = RowsStep; Render(keepScroll: false); };
        Scroller.ViewChanged += (_, _) =>
        {
            if (_more && Scroller.ScrollableHeight - Scroller.VerticalOffset < LoadMoreWithin) ShowMore();
        };
        var toolbar = new Grid { ColumnSpacing = 8, RowSpacing = 8, Margin = new Thickness(0, 8, 0, 0) };
        toolbar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        for (int i = 0; i < 2; i++)
        {
            toolbar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            toolbar.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        }
        toolbar.Children.Add(_search);
        Grid.SetColumn(_sort, 1);
        toolbar.Children.Add(_sort);
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8, HorizontalAlignment = HorizontalAlignment.Left };
        buttons.Children.Add(Build.Button(S.LibraryExpandAll, (_, _) => SetAllOpen(true)));
        buttons.Children.Add(Build.Button(S.LibraryCollapseAll, (_, _) => SetAllOpen(false)));
        buttons.Children.Add(Build.Button(S.Reload, (_, _) => Host.Send("reload_models"), "\uE72C"));
        buttons.Children.Add(Build.Button(S.LibraryAdd, async (_, _) => await AddVoices(), "\uE710"));
        Grid.SetColumn(buttons, 2);
        toolbar.Children.Add(buttons);
        // The buttons go below the search box when they would leave it too little of the line.
        toolbar.SizeChanged += (_, args) =>
        {
            double left = args.NewSize.Width - _sort.ActualWidth - buttons.ActualWidth - 2 * toolbar.ColumnSpacing;
            bool narrow = left < SearchMinWidth;
            Grid.SetRow(buttons, narrow ? 1 : 0);
            Grid.SetColumn(buttons, narrow ? 0 : 2);
            Grid.SetColumnSpan(buttons, narrow ? 3 : 1);
        };

        _attention.ActionButton = Build.Button(S.LibraryAttentionDismiss, (_, _) => Host.Send("acknowledge_upgrades"));
        Column.Children.Add(_attention);
        Column.Children.Add(toolbar);
        Column.Children.Add(_count);
        Column.Children.Add(_groups);
    }

    public override void Update(EngineState state) => Render();

    /// Voice files chosen in a file picker, imported as if dropped on the window.
    async Task AddVoices()
    {
        var picker = new Windows.Storage.Pickers.FileOpenPicker();
        foreach (var type in new[] { ".cvc", ".json" }) picker.FileTypeFilter.Add(type);
        WinRT.Interop.InitializeWithWindow.Initialize(picker, Host.Hwnd);
        var files = await picker.PickMultipleFilesAsync();
        var paths = files.Select(file => file.Path).Where(path => !string.IsNullOrEmpty(path)).ToList();
        if (paths.Count > 0) Host.ImportModels(paths);
    }

    /// Rebuild the rows when something shown changed; `keepScroll` false starts the new list at its top.
    void Render(bool keepScroll = true)
    {
        if (Host.State is not { } state) return;
        bool newest = _sort.SelectedIndex == 1;
        string query = _search.Text ?? "";
        string? convertingWith = state.Running && state.Function == "vc" ? state.Settings.ModelName : null;
        string previewKey = state.MergePreview is null
            ? ""
            : string.Join(",", state.MergePreview.Voices.Select(v => v.Name));
        // Rebuilding the rows resets focus and hover, so only when something shown changed.
        string key = string.Join("\n", state.Models.Select(m =>
                $"{m.Name}\t{m.Voice}\t{m.SizeBytes}\t{m.Modified}\t{m.Upgrade?.Level}\t{m.Upgrade?.Dismissed}\t{m.Upgrade?.CanUpdate}\t{m.Upgrade?.Seen}\t{m.Upgrade?.Recordings}"))
            + $"\n{query}\n{newest}\n{state.Settings.ModelName}\n{convertingWith}\n{previewKey}\n{state.VoiceUpdate}\n"
            + string.Join("\t", state.Voices.Select(v => $"{v.Name}:{v.Checkpoint}"))
            + "\n" + (_open is null ? "-" : string.Join("\t", _open.Order()))
            + "\n" + (_searchOpen is null ? "-" : string.Join("\t", _searchOpen.Order()));
        if (key == _rendered) return;
        _rendered = key;

        int attention = Library.AttentionCount(state);
        var (updates, rebuilds) = Library.AttentionKinds(state);
        _attention.IsOpen = attention > 0;
        _attention.Title = S.LibraryAttentionTitle(attention);
        _attention.Message = string.Join(" ", new[]
        {
            updates > 0 ? S.LibraryAttentionUpdates(updates) : null,
            rebuilds > 0 ? S.LibraryAttentionRebuilds(rebuilds) : null,
            S.LibraryAttentionBody,
        }.OfType<string>());

        var groups = Library.Grouped(state.Models, query, newest);
        _count.Text = S.LibraryCount(groups.Sum(group => group.Models.Count), state.Models.Count);
        _groups.Children.Clear();
        if (state.Models.Count == 0) _groups.Children.Add(Build.Text(S.ModelsEmpty));
        else if (groups.Count == 0) _groups.Children.Add(Build.Text(S.LibraryNoMatch));
        // Built up to _limit rows (also part of one voice's checkpoints); nearing the end of the page, or the
        // button, appends more. A state change rebuilds as many rows as were shown.
        _shown = groups;
        _query = query;
        _convertingWith = convertingWith;
        _nextGroup = _nextModel = 0;
        _openSection = null;
        _moreButton = null;
        double offset = keepScroll ? Scroller.VerticalOffset : 0;
        _more = false;
        Append(state, _limit, arm: false);
        // Rebuilt rows lose focus, which can scroll the page: put it back (or at the top), then let scrolling
        // near the end build more.
        var low = Microsoft.UI.Dispatching.DispatcherQueuePriority.Low;
        DispatcherQueue.TryEnqueue(low, () => Scroller.ChangeView(null, offset, null, true));
        DispatcherQueue.TryEnqueue(low, () => _more = _nextGroup < _shown.Count);
    }

    /// Build up to `rows` more rows (voice headers and checkpoints) from where the last build stopped.
    void Append(EngineState state, int rows, bool arm = true)
    {
        if (_moreButton is not null) { _groups.Children.Remove(_moreButton); _moreButton = null; }
        string selectedVoice = SelectedVoice(state);
        while (rows > 0 && _nextGroup < _shown.Count)
        {
            var (voice, models) = _shown[_nextGroup];
            if (_openSection is null)  // a new voice: its header first
            {
                bool open = IsOpen(voice, selectedVoice);
                var group = new StackPanel { Spacing = 8 };
                group.Children.Add(VoiceHeader(voice, models.Count, open, state, _convertingWith));
                _groups.Children.Add(group);
                rows--;
                if (!open) { _nextGroup++; continue; }
                _openSection = new SettingsSection(null);
                group.Children.Add(_openSection);
            }
            while (rows > 0 && _nextModel < models.Count)
            {
                _openSection.Add(ModelRow(models[_nextModel++], state, _convertingWith));
                rows--;
            }
            if (_nextModel >= models.Count) { _nextGroup++; _nextModel = 0; _openSection = null; }
        }
        bool more = _nextGroup < _shown.Count;
        if (more)
        {
            _moreButton = Build.Button(S.LibraryShowMore, (_, _) => ShowMore());
            _groups.Children.Add(_moreButton);
        }
        // Only once the new rows are laid out: until then the page's height is stale and scrolling would add more.
        if (arm) DispatcherQueue.TryEnqueue(Microsoft.UI.Dispatching.DispatcherQueuePriority.Low, () => _more = more);
    }

    void ShowMore()
    {
        if (Host.State is not { } state || _nextGroup >= _shown.Count) return;
        _more = false;
        _limit += RowsStep;
        Append(state, RowsStep);
    }

    static string SelectedVoice(EngineState state) =>
        state.Models.FirstOrDefault(model => model.Name == state.Settings.ModelName) is { } selected ? Library.VoiceOf(selected) : "";

    bool Searching => !string.IsNullOrWhiteSpace(_query);

    /// While searching, every voice it finds is open until the user closes one; otherwise those the user opened,
    /// or only the voice in use until they open or close one.
    bool IsOpen(string voice, string selectedVoice) => Searching
        ? (_searchOpen?.Contains(voice) ?? true)
        : (_open?.Contains(voice) ?? string.Equals(voice, selectedVoice, StringComparison.OrdinalIgnoreCase));

    void Toggle(string voice)
    {
        if (Host.State is not { } state) return;
        var open = Searching
            ? (_searchOpen ??= new HashSet<string>(_shown.Select(group => group.Voice), StringComparer.OrdinalIgnoreCase))
            : (_open ??= new HashSet<string>(StringComparer.OrdinalIgnoreCase) { SelectedVoice(state) });
        if (!open.Remove(voice)) open.Add(voice);
        Render();
    }

    void SetAllOpen(bool open)
    {
        if (Host.State is not { } state) return;
        if (Searching)
            _searchOpen = open ? null : new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        else
            _open = new HashSet<string>(open ? state.Models.Select(Library.VoiceOf) : Enumerable.Empty<string>(), StringComparer.OrdinalIgnoreCase);
        if (!open) _limit = RowsStep;
        Render(keepScroll: open);
    }

    /// The voice's title, which opens or closes it, with its update badge and delete button at the right.
    Grid VoiceHeader(string voice, int count, bool open, EngineState state, string? convertingWith)
    {
        var header = new Grid { ColumnSpacing = 8 };
        header.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        header.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        var title = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        title.Children.Add(new FontIcon { Glyph = open ? "\uE70D" : "\uE76C", FontSize = 12 });
        title.Children.Add(Build.Text(S.LibraryVoice(voice, count), "SectionTitleStyle"));
        var toggle = new Button
        {
            Content = title,
            Background = new Microsoft.UI.Xaml.Media.SolidColorBrush(Windows.UI.Color.FromArgb(0, 0, 0, 0)),
            BorderThickness = new Thickness(0),
            HorizontalAlignment = HorizontalAlignment.Stretch,
            HorizontalContentAlignment = HorizontalAlignment.Left,
        };
        toggle.Click += (_, _) => Toggle(voice);
        header.Children.Add(toggle);
        var trailing = Build.Row(UpgradeBadge(voice, state), VoiceDeleteButton(voice, state, convertingWith));
        trailing.VerticalAlignment = VerticalAlignment.Center;
        Grid.SetColumn(trailing, 1);
        header.Children.Add(trailing);
        return header;
    }

    SettingRow ModelRow(Model model, EngineState state, string? convertingWith)
    {
        string title = Library.CheckpointLabel(model);
        bool selected = model.Name == state.Settings.ModelName && state.MergePreview is null;
        bool inUse = convertingWith == model.Name || state.IsInMergePreview(model.Name);

        var use = Build.Button(selected ? S.LibrarySelected : S.LibraryUse,
            (_, _) => Host.SendSetting("model_name", model.Name));
        use.IsEnabled = !selected;
        var rename = Build.IconButton("\uE8AC", inUse ? S.LibraryRenameInUse : S.LibraryRename, async (_, _) => await Rename(model.Name));
        rename.IsEnabled = !inUse;
        var export = Build.IconButton("\uE72D", S.LibraryExport, async (_, _) => await Export(model.Name));
        var folder = Build.IconButton("\uE838", S.LibraryOpenFolder, (_, _) => OpenFolder(model));
        var delete = Build.IconButton("\uE74D", inUse ? S.LibraryDeleteInUse : S.LibraryDelete, async (_, _) => await Delete(model.Name));
        ((FontIcon)delete.Content).Foreground = Build.CriticalBrush;
        delete.IsEnabled = !inUse;
        // A disabled button shows no tooltip, so the reason sits on a wrapper.
        var controls = Build.Row(use, Tip(rename, inUse ? S.LibraryRenameInUse : S.LibraryRename), export, folder,
            Tip(delete, inUse ? S.LibraryDeleteInUse : S.LibraryDelete));

        var row = new SettingRow(title, $"{Library.FormatSize(model.SizeBytes)} · {Library.FormatDate(model.Modified)}", controls)
        {
            Glyph = selected ? "\uE73E" : null,
        };
        ToolTipService.SetToolTip(row, model.Name);
        return row;
    }

    /// Moves the voice and all its checkpoints (also those a search hides) to the Recycle Bin.
    Border VoiceDeleteButton(string voice, EngineState state, string? convertingWith)
    {
        var checkpoints = state.Models
            .Where(model => string.Equals(Library.VoiceOf(model), voice, StringComparison.OrdinalIgnoreCase))
            .ToList();
        bool inUse = checkpoints.Any(model => model.Name == convertingWith || state.IsInMergePreview(model.Name));
        string tip = inUse ? S.LibraryDeleteVoiceInUse : S.LibraryDeleteVoice;
        var delete = Build.IconButton("\uE74D", tip, async (_, _) => await DeleteVoice(voice, checkpoints.Count));
        ((FontIcon)delete.Content).Foreground = Build.CriticalBrush;
        delete.IsEnabled = !inUse;
        return Tip(delete, tip);
    }

    List<Model> Checkpoints(string voice, EngineState state) => state.Models
        .Where(model => string.Equals(Library.VoiceOf(model), voice, StringComparison.OrdinalIgnoreCase))
        .ToList();

    /// "Update available" or "Rebuild recommended" when the voice would gain from one, opening what it would
    /// bring; "Updating…" while it is being updated; nothing otherwise.
    UIElement UpgradeBadge(string voice, EngineState state)
    {
        if (string.Equals(state.VoiceUpdate, voice, StringComparison.OrdinalIgnoreCase))
            return Build.Caption(S.LibraryUpdating);
        var upgrade = Library.UpgradeModel(voice, Checkpoints(voice, state), state.Settings.ModelName, state.Voices)?.Upgrade;
        if (upgrade is null || !upgrade.Shows) return new StackPanel();
        var badge = Build.Button(upgrade.Level == "rebuild" ? S.LibraryRebuildBadge : S.LibraryUpdateBadge,
            async (_, _) => await ShowUpgrade(voice), "\uE895", "AccentButtonStyle");
        ToolTipService.SetToolTip(badge, S.LibraryUpgradeTip);
        return badge;
    }

    async Task ShowUpgrade(string voice)
    {
        if (_upgradeOpen) return;
        _upgradeOpen = true;
        try
        {
            await ShowUpgradeDialog(voice);
        }
        finally
        {
            _upgradeOpen = false;
        }
    }

    async Task ShowUpgradeDialog(string voice)
    {
        if (Host.State is not { } state) return;
        var checkpoints = Checkpoints(voice, state);
        var upgrade = Library.UpgradeModel(voice, checkpoints, state.Settings.ModelName, state.Voices)?.Upgrade;
        if (upgrade is null) return;
        var body = new StackPanel { Spacing = 8 };
        HyperlinkButton? useRecordings = null;
        void AddItems(string kind)
        {
            foreach (var item in upgrade.Items.Where(item => item.Kind == kind)) body.Children.Add(Build.Text($"• {item.Text}"));
        }
        if (upgrade.Has("update"))
        {
            body.Children.Add(Build.Text(S.UpgradeUpdateHeading, "BodyStrongTextBlockStyle"));
            AddItems("update");
            if (!upgrade.Recordings)  // a voice from someone else: the update estimates its brightness from the voice
            {
                body.Children.Add(Build.Caption(S.UpgradeEstimate));
                useRecordings = new HyperlinkButton { Content = S.UpgradeUseRecordings, Padding = new Thickness(0) };
                body.Children.Add(useRecordings);
            }
        }
        if (upgrade.Has("rebuild"))
        {
            body.Children.Add(Build.Text(S.UpgradeRebuildHeading, "BodyStrongTextBlockStyle"));
            AddItems("rebuild");
            body.Children.Add(Build.Caption(S.UpgradeRebuildHow));
        }
        if (!upgrade.Tracked) body.Children.Add(Build.Caption(S.UpgradeUntracked));
        bool inUse = state.Running && state.Function == "vc"
            && checkpoints.Any(model => model.Name == state.Settings.ModelName || state.IsInMergePreview(model.Name));
        if (upgrade.Has("update") && inUse) body.Children.Add(Build.Caption(S.UpgradeInUse));
        var dialog = new ContentDialog
        {
            XamlRoot = Host.XamlRoot,
            Title = S.UpgradeTitle(voice),
            Content = new ScrollViewer { Content = body, MaxHeight = 360 },
            SecondaryButtonText = S.UpgradeDismiss,
            CloseButtonText = S.UpgradeNotNow,
            DefaultButton = ContentDialogButton.Close,
        };
        bool ready = !inUse && state.VoiceUpdate is null;
        if (upgrade.Has("update"))
        {
            dialog.PrimaryButtonText = S.UpgradeUpdateNow;
            dialog.IsPrimaryButtonEnabled = upgrade.CanUpdate && ready;
            dialog.DefaultButton = ContentDialogButton.Primary;
        }
        bool pickRecordings = false;
        if (useRecordings is not null)
        {
            useRecordings.IsEnabled = ready;
            useRecordings.Click += (_, _) =>
            {
                pickRecordings = true;
                dialog.Hide();
            };
        }
        var result = await dialog.ShowAsync();
        if (pickRecordings)
        {
            var picker = new Windows.Storage.Pickers.FolderPicker();
            picker.FileTypeFilter.Add("*");
            WinRT.Interop.InitializeWithWindow.Initialize(picker, Host.Hwnd);
            if (await picker.PickSingleFolderAsync() is { } folder)
                Host.Send("update_voice", new JsonObject { ["voice"] = voice, ["audio"] = folder.Path });
            return;
        }
        if (result == ContentDialogResult.Primary) Host.Send("update_voice", new JsonObject { ["voice"] = voice });
        else if (result == ContentDialogResult.Secondary) Host.Send("dismiss_upgrade", new JsonObject { ["voice"] = voice });
    }

    async Task DeleteVoice(string voice, int count)
    {
        var dialog = new ContentDialog
        {
            XamlRoot = Host.XamlRoot,
            Title = S.DeleteVoiceTitle,
            Content = Build.Text(S.DeleteVoiceBody(voice, count)),
            PrimaryButtonText = S.DeleteModelConfirm,
            CloseButtonText = S.Cancel,
            DefaultButton = ContentDialogButton.Close,
        };
        if (await dialog.ShowAsync() == ContentDialogResult.Primary)
            Host.Send("delete_voice", new JsonObject { ["voice"] = voice });
    }

    static Border Tip(UIElement child, string tip)
    {
        var wrapper = new Border { Child = child, Background = new Microsoft.UI.Xaml.Media.SolidColorBrush(Windows.UI.Color.FromArgb(0, 0, 0, 0)) };
        ToolTipService.SetToolTip(wrapper, tip);
        return wrapper;
    }

    /// The folder the engine reports for the model (a checkpoint lives in its voice's folder, not
    /// one named after it); models\<name> from an older engine. Explorer opens the home folder
    /// for a path that doesn't exist, so that is checked first.
    void OpenFolder(Model model)
    {
        var folder = model.Folder;
        if (string.IsNullOrEmpty(folder))
        {
            var root = EngineConnection.ProjectDir();
            if (root is null) return;
            folder = Path.Combine(root, "models", model.Name);
        }
        if (!Directory.Exists(folder))
        {
            Host.Toast($"{folder} not found");
            return;
        }
        try
        {
            Process.Start(new ProcessStartInfo("explorer.exe") { ArgumentList = { folder } });
        }
        catch (Exception error)
        {
            Host.Toast(error.Message);
        }
    }

    async Task Export(string name)
    {
        var picker = new Windows.Storage.Pickers.FileSavePicker
        {
            SuggestedFileName = name,
            SuggestedStartLocation = Windows.Storage.Pickers.PickerLocationId.DocumentsLibrary,
        };
        picker.FileTypeChoices.Add(S.VoiceFileType, new List<string> { ".cvc" });
        WinRT.Interop.InitializeWithWindow.Initialize(picker, Host.Hwnd);
        var file = await picker.PickSaveFileAsync();
        // The picker creates an empty file; the engine replaces it with the voice.
        if (file is not null) Host.Send("export_model", new JsonObject { ["name"] = name, ["path"] = file.Path });
    }

    async Task Delete(string name)
    {
        var dialog = new ContentDialog
        {
            XamlRoot = Host.XamlRoot,
            Title = S.DeleteModelTitle,
            Content = Build.Text(S.DeleteModelBody(name)),
            PrimaryButtonText = S.DeleteModelConfirm,
            CloseButtonText = S.Cancel,
            DefaultButton = ContentDialogButton.Close,
        };
        if (await dialog.ShowAsync() == ContentDialogResult.Primary)
            Host.Send("delete_model", new JsonObject { ["name"] = name });
    }

    async Task Rename(string name)
    {
        var input = new TextBox { Text = name };
        var dialog = new ContentDialog
        {
            XamlRoot = Host.XamlRoot,
            Title = S.RenameModelTitle,
            Content = new StackPanel { Spacing = 12, Children = { Build.Text(S.RenameModelBody), input } },
            PrimaryButtonText = S.RenameModelConfirm,
            CloseButtonText = S.Cancel,
            DefaultButton = ContentDialogButton.Primary,
            IsPrimaryButtonEnabled = false,
        };
        input.TextChanged += (_, _) =>
        {
            var trimmed = input.Text.Trim();
            dialog.IsPrimaryButtonEnabled = trimmed.Length > 0 && trimmed != name;
        };
        dialog.Opened += (_, _) =>
        {
            input.Focus(FocusState.Programmatic);
            input.SelectAll();
        };
        if (await dialog.ShowAsync() == ContentDialogResult.Primary)
        {
            var newName = input.Text.Trim();
            if (newName.Length > 0 && newName != name)
                Host.Send("rename_model", new JsonObject { ["name"] = name, ["new_name"] = newName });
        }
    }
}
