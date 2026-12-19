

import csv
from flask import Flask, render_template, request, redirect, url_for, session, flash, Response, stream_with_context, jsonify
from database import get_db_connection
from werkzeug.security import generate_password_hash, check_password_hash
import os
from dotenv import load_dotenv
import uuid
import torch
import numpy as np
import io
import time

from PIL import Image

from algorithms.agent import DQNAgent
from algorithms.environment import create_environment
from catch_environment import CatchGameEnv

load_dotenv()

app = Flask(__name__)
dqn_game_finished = False
catch_games = {}
app.secret_key = os.getenv("SECRET_KEY", "development-secret-key")



@app.route("/dqn-results")
def dqn_results():

    if "user_id" not in session:
        return redirect(url_for("login"))

    history_file = os.path.join(
        app.root_path,
        "training_history.csv"
    )

    if not os.path.exists(history_file):
        flash("DQN training results are not available yet.")
        return redirect(url_for("dashboard"))

    with open(history_file, "r", newline="") as file:
        reader = csv.DictReader(file)
        history = list(reader)

    if not history:
        flash("No DQN training records found.")
        return redirect(url_for("dashboard"))

    rewards = [float(row["Reward"]) for row in history]
    losses = [float(row["Average_Loss"]) for row in history]

    return render_template(
        "dqn_results.html",
        username=session["username"],
        total_episodes=len(history),
        average_reward=round(sum(rewards) / len(rewards), 2),
        maximum_reward=max(rewards),
        average_loss=round(sum(losses) / len(losses), 6),
        episodes=[int(row["Episode"]) for row in history],
        rewards=rewards,
        losses=losses
    )



# PUBLIC HOMEPAGE
@app.route("/")
def dashboard():

    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute("SELECT COUNT(*) FROM users")
        total_users = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM experiments")
        total_experiments = cursor.fetchone()[0]

        cursor.close()
        connection.close()

        return render_template(
            "index.html",
            total_users=total_users,
            total_experiments=total_experiments,
            username=session.get("username")
        )

    except Exception as error:
        return f"Database error: {error}", 500


@app.route("/experiments")
def experiments():
    if "user_id" not in session:
        return redirect(url_for("login"))

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    cursor.execute(
        """
        SELECT * FROM experiments
        WHERE user_id = %s
        ORDER BY created_at DESC
        """,
        (session["user_id"],)
    )

    experiments = cursor.fetchall()

    cursor.close()
    connection.close()

    return render_template(
        "experiments.html",
        experiments=experiments
    )


@app.route("/experiments/add", methods=["GET", "POST"])
def add_experiment():
    if "user_id" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        game_name = request.form["game_name"]
        algorithm = request.form["algorithm"]
        try:
           episodes = int(request.form["episodes"])

           if episodes < 1 or episodes > 100000:
                  raise ValueError

        except ValueError:
                flash("Episodes must be between 1 and 100000.")
                return redirect(url_for("add_experiment"))

        notes = request.form.get("notes", "").strip()
        
        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute(
            """
            INSERT INTO experiments
            (user_id, game_name, algorithm, episodes, notes)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (session["user_id"], game_name, algorithm, episodes, notes)
        )

        connection.commit()
        cursor.close()
        connection.close()

        flash("Experiment added successfully!", "success")
        return redirect(url_for("experiments"))

    return render_template("add_experiment.html")


@app.route("/experiments/edit/<int:experiment_id>", methods=["GET", "POST"])
def edit_experiment(experiment_id):

    if "user_id" not in session:
        return redirect(url_for("login"))

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    if request.method == "POST":

        game_name = request.form["game_name"]
        algorithm = request.form["algorithm"]
        episodes = int(request.form["episodes"])
        notes = request.form.get("notes", "").strip()

        cursor.execute(
            """
            UPDATE experiments
            SET game_name = %s,
                algorithm = %s,
                episodes = %s,
                notes = %s
            WHERE id = %s AND user_id = %s
            """,
            (
                game_name,
                algorithm,
                episodes,
                notes,
                experiment_id,
                session["user_id"]
            )
        )

        connection.commit()
        cursor.close()
        connection.close()

        flash("Experiment updated successfully!")
        return redirect(url_for("experiments"))

    cursor.execute(
        """
        SELECT * FROM experiments
        WHERE id = %s AND user_id = %s
        """,
        (experiment_id, session["user_id"])
    )

    experiment = cursor.fetchone()

    cursor.close()
    connection.close()

    if not experiment:
        return "Experiment not found.", 404

    return render_template(
        "edit_experiment.html",
        experiment=experiment
    )



@app.route("/experiments/delete/<int:experiment_id>", methods=["POST"])
def delete_experiment(experiment_id):

    if "user_id" not in session:
        return redirect(url_for("login"))

    connection = get_db_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        DELETE FROM experiments
        WHERE id = %s AND user_id = %s
        """,
        (experiment_id, session["user_id"])
    )

    connection.commit()

    deleted = cursor.rowcount

    cursor.close()
    connection.close()

    if deleted:
        flash("Experiment deleted successfully!")
    else:
        flash("Experiment not found.")

    return redirect(url_for("experiments"))



@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form["username"].strip()
        email = request.form["email"].strip()
        password = request.form["password"]

        if not username or not email or not password:
            flash("All fields are required.")
            return redirect(url_for("register"))

        if len(password) < 8:
            flash("Password must be at least 8 characters.")
            return redirect(url_for("register"))

        password_hash = generate_password_hash(password)

        connection = None
        cursor = None

        try:
            connection = get_db_connection()
            cursor = connection.cursor()

            cursor.execute(
                """
                INSERT INTO users (username, email, password_hash)
                VALUES (%s, %s, %s)
                """,
                (username, email, password_hash)
            )

            connection.commit()

            flash("Registration successful! Please log in.")
            return redirect(url_for("login"))

        except Exception as error:
            if connection:
                connection.rollback()

            if "1062" in str(error):
                flash("Username or email already exists.")
            else:
                flash("Registration failed. Please try again.")

            return redirect(url_for("register"))

        finally:
            if cursor:
                cursor.close()
            if connection:
                connection.close()

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form["username"].strip()
        password = request.form["password"]

        connection = None
        cursor = None

        try:
            connection = get_db_connection()
            cursor = connection.cursor(dictionary=True)

            cursor.execute(
                "SELECT * FROM users WHERE username = %s",
                (username,)
            )

            user = cursor.fetchone()

            if user and check_password_hash(
                user["password_hash"], password
            ):
                session.clear()
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                session["role"] = user["role"]

                if user["role"] == "admin":
                    return redirect(url_for("admin_dashboard"))

                return redirect(url_for("dashboard"))

            flash("Invalid username or password.")
            return redirect(url_for("login"))

        except Exception:
            flash("Login failed. Please try again.")
            return redirect(url_for("login"))

        finally:
            if cursor:
                cursor.close()
            if connection:
                connection.close()

    return render_template("login.html")

@app.route("/admin")
def admin_dashboard():

    if "user_id" not in session:
        return redirect(url_for("login"))

    if session.get("role") != "admin":
        return "Access Denied!", 403

    return render_template(
        "admin.html",
        username=session["username"]
    )


@app.route("/admin/users")
def admin_users():

    if "user_id" not in session:
        return redirect(url_for("login"))

    if session.get("role") != "admin":
        return "Access Denied!", 403

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    cursor.execute("""
        SELECT id, username, email, role, created_at
        FROM users
        ORDER BY created_at DESC
    """)

    users = cursor.fetchall()

    cursor.close()
    connection.close()

    return render_template(
        "admin_users.html",
        users=users,
        username=session["username"]
    )

@app.route("/admin/users/edit/<int:user_id>", methods=["GET", "POST"])
def edit_user(user_id):

    if "user_id" not in session:
        return redirect(url_for("login"))

    if session.get("role") != "admin":
        return "Access Denied!", 403

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)


    cursor.execute(
        "SELECT id, username, email, role FROM users WHERE id = %s",
        (user_id,)
    )
    user = cursor.fetchone()

    if not user:
        cursor.close()
        connection.close()
        return "User not found!", 404

    if request.method == "POST":
        username = request.form["username"].strip()
        email = request.form["email"].strip()
        role = request.form["role"]

        if not username or not email or role not in ("admin", "user"):
            flash("Please enter valid user details.")
        else:
            try:
                cursor.execute("""
                    UPDATE users
                    SET username = %s, email = %s, role = %s
                    WHERE id = %s
                """, (username, email, role, user_id))

                connection.commit()
                flash("User updated successfully!")

                cursor.close()
                connection.close()
                return redirect(url_for("admin_users"))

            except Exception:
                connection.rollback()
                flash("Could not update user. Username or email may already exist.")

    cursor.close()
    connection.close()

    return render_template("edit_user.html", user=user)


@app.route("/admin/users/delete/<int:user_id>", methods=["POST"])
def delete_user(user_id):

    if "user_id" not in session:
        return redirect(url_for("login"))

    if session.get("role") != "admin":
        return "Access Denied!", 403

 
    if user_id == session["user_id"]:
        flash("You cannot delete your own account!")
        return redirect(url_for("admin_users"))

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        
        cursor.execute(
            "SELECT id, username, role FROM users WHERE id = %s",
            (user_id,)
        )
        user = cursor.fetchone()

        if not user:
            flash("User not found!")
            return redirect(url_for("admin_users"))

        if user["role"] == "admin":
            cursor.execute(
                "SELECT COUNT(*) AS total FROM users WHERE role = 'admin'"
            )
            admin_count = cursor.fetchone()["total"]

            if admin_count <= 1:
                flash("Cannot delete the last administrator!")
                return redirect(url_for("admin_users"))

        
        cursor.execute(
            "DELETE FROM users WHERE id = %s",
            (user_id,)
        )

        connection.commit()
        flash("User deleted successfully!")

    except Exception:
        connection.rollback()
        flash("Unable to delete user!")

    finally:
        cursor.close()
        connection.close()

    return redirect(url_for("admin_users"))



@app.route("/dqn-game")
def dqn_game():
    if "user_id" not in session:
        return redirect(url_for("login"))

    return render_template(
        "dqn_game.html",
        username=session["username"]
    )

# CUSTOM CATCH GAME
@app.route("/catch-game")
def catch_game():
    if "user_id" not in session:
        return redirect(url_for("login"))

    return render_template("catch_game.html")


@app.route("/catch-reset", methods=["POST"])
def catch_reset():
    if "user_id" not in session:
        return jsonify({"error": "Login required"}), 401

    env = CatchGameEnv()
    state, info = env.reset()

    game_id = str(uuid.uuid4())
    catch_games[game_id] = env

    session["catch_game_id"] = game_id

    return jsonify({
        "state": state.tolist(),
        "score": env.score,
        "missed": env.missed
    })


@app.route("/catch-step", methods=["POST"])
def catch_step():
    if "user_id" not in session:
        return jsonify({"error": "Login required"}), 401

    game_id = session.get("catch_game_id")
    env = catch_games.get(game_id)

    if env is None:
        return jsonify({"error": "Start a new game first"}), 400

    data = request.get_json(silent=True) or {}

    try:
        action = int(data.get("action", 1))
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid action"}), 400

    if action not in (0, 1, 2):
        return jsonify({"error": "Invalid action"}), 400

    state, reward, terminated, truncated, info = env.step(action)

    return jsonify({
        "state": state.tolist(),
        "reward": reward,
        "score": info["score"],
        "missed": info["missed"],
        "done": terminated or truncated
    })


@app.route("/dqn-video")
def dqn_video():
    if "user_id" not in session:
        return redirect(url_for("login"))

    def generate_frames():
        global dqn_game_finished
        dqn_game_finished = False

        env = create_environment(render_mode="rgb_array")

        try:
            number_of_actions = env.action_space.n
            agent = DQNAgent(number_of_actions)

            checkpoint = os.path.join(
                app.root_path, "models", "dqn_final.pth"
            )

            agent.policy_net.load_state_dict(
                torch.load(checkpoint, map_location=agent.device)
            )
            agent.policy_net.eval()

            state, info = env.reset()

            
            state, reward, terminated, truncated, info = env.step(1)

            total_steps = 0
            previous_lives = env.unwrapped.ale.lives()

            while not (terminated or truncated) and total_steps < 500:

                current_lives = env.unwrapped.ale.lives()

                if current_lives < previous_lives:
                    action = 1
                else:
                    state_tensor = torch.as_tensor(
                        np.asarray(state, dtype=np.float32) / 255.0,
                        device=agent.device
                    ).unsqueeze(0)

                    with torch.no_grad():
                        action = agent.policy_net(
                            state_tensor
                        ).argmax(dim=1).item()

                state, reward, terminated, truncated, info = env.step(action)

                frame = env.render()

                if frame is not None:
                    image = Image.fromarray(frame).convert("RGB")
                    buffer = io.BytesIO()
                    image.save(buffer, format="JPEG")

                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n"
                        + buffer.getvalue()
                        + b"\r\n"
                    )

                previous_lives = current_lives
                total_steps += 1
                time.sleep(0.03)

        finally:
            env.close()
            dqn_game_finished = True

    return Response(
        stream_with_context(generate_frames()),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/dqn-status")
def dqn_status():
    if "user_id" not in session:
        return jsonify({"finished": True}), 401

    return jsonify({"finished": dqn_game_finished})

# LOGOUT
@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.")
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True, port=5000)

