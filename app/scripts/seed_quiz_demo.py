"""A lecture for trying the quiz agents on a local machine: the text is already split into chunks.

Run it after seed_demo. It needs no files, no OCR and no embeddings: the agents read the chunks from the database,
so the only paid service the check needs is the model of the agents (OPENAI_API_KEY).

    docker compose exec backend python -m app.scripts.seed_quiz_demo
"""

from sqlalchemy.orm import Session

from app import config
from app.chunking import CHUNKER_VERSION
from app.database import SessionLocal
from app.models.catalog import Course, Lesson, LessonMaterial, Module
from app.models.chunk import MaterialChunk
from app.models.quiz import Quiz
from app.scripts.seed_demo import PASSWORD, TEACHERS

COURSE_TITLE = "Python for Beginners"
MATERIAL_TITLE = "Functions and errors in Python (demo lecture)"
FILE_KEY = "demo/functions-and-errors.docx"
SOURCE_KEY = "demo/functions-and-errors.extracted.json"

LECTURE = [
    (
        "Functions",
        "What a function is",
        "A function is a named block of code that does one job. You define it with the def keyword, followed by the "
        "name, parentheses and a colon. The body of the function is indented. A function runs only when it is called, "
        "so the same code can be used many times without copying it. Small functions that do one thing are easier to "
        "test and to read than one long script.",
    ),
    (
        "Functions",
        "Parameters and return values",
        "Parameters are the names in the parentheses of the definition. Arguments are the values you pass when you "
        "call the function. The return statement ends the function and sends a value back to the caller. A function "
        "without a return statement returns None. A parameter can have a default value, and then the caller may leave "
        "that argument out.",
    ),
    (
        "Functions",
        "Scope of variables",
        "A variable created inside a function is local: it exists only while the function runs and cannot be used "
        "outside. A variable created at the top of the file is global and can be read inside a function. To assign to "
        "a global variable from a function you must declare it with the global keyword, but it is usually better to "
        "pass values in as arguments and return the result.",
    ),
    (
        "Errors",
        "Exceptions",
        "When something goes wrong at run time, Python raises an exception, for example ZeroDivisionError when you "
        "divide by zero or ValueError when int() gets text that is not a number. An exception that nobody handles "
        "stops the program and prints a traceback. The traceback shows the line where the error happened and the chain "
        "of calls that led to it.",
    ),
    (
        "Errors",
        "Handling errors with try and except",
        "You handle an exception with a try block followed by one or more except blocks. The code that may fail goes "
        "into try. The except block names the exception it handles and runs only when that exception occurs. Catch "
        "the specific exception you expect, because a bare except hides real bugs. The finally block runs in every "
        "case and is used to release resources such as files.",
    ),
    (
        "Errors",
        "Raising your own exceptions",
        "Use the raise keyword to signal that a function cannot do its job, for example when an argument has an "
        "invalid value. Choose the exception type that describes the problem: ValueError for a wrong value and "
        "TypeError for a wrong type. A clear message in the exception tells the caller what to fix. Checking input at "
        "the start of a function makes failures easier to find.",
    ),
    (
        "Files",
        "Reading and writing files",
        "The with statement opens a file and closes it automatically when the block ends, even if an error happens "
        "inside. Open a file with open(path, mode): the mode r reads, w writes and replaces the file, and a appends "
        "to the end. Reading a file that does not exist raises FileNotFoundError, which is a good case for try and "
        "except.",
    ),
]


def find_target(db: Session) -> tuple[Course, Lesson] | None:
    course = db.query(Course).filter(Course.title == COURSE_TITLE).first()
    if course is None:
        return None
    lesson = (
        db.query(Lesson)
        .join(Module, Lesson.module_id == Module.id)
        .join(Quiz, Quiz.module_id == Module.id)
        .filter(Module.course_id == course.id)
        .order_by(Module.position, Lesson.position)
        .first()
    )
    return (course, lesson) if lesson else None


def main() -> None:
    if config.APP_ENV == "production":
        raise SystemExit("Refusing to create demo data in production")
    with SessionLocal() as db:
        target = find_target(db)
        if target is None:
            raise SystemExit("Run seed_demo first: the course 'Python for Beginners' with a quiz is not there.")
        course, lesson = target
        exists = (
            db.query(LessonMaterial)
            .filter(LessonMaterial.lesson_id == lesson.id, LessonMaterial.title == MATERIAL_TITLE)
            .first()
        )
        if exists:
            print(f"The demo lecture is already there (material {exists.id}).")
            return
        material = LessonMaterial(
            lesson_id=lesson.id,
            title=MATERIAL_TITLE,
            file_key=FILE_KEY,
            original_filename="functions-and-errors.docx",
            size_bytes=sum(len(text) for _, _, text in LECTURE),
            processing_status="done",
            text_key=SOURCE_KEY,
            chunks_version=CHUNKER_VERSION,
        )
        db.add(material)
        db.flush()
        for position, (section, heading, text) in enumerate(LECTURE):
            db.add(
                MaterialChunk(
                    material_id=material.id,
                    chunk_index=position,
                    content=text,
                    token_count=len(text.split()),
                    headings=[section, heading],
                    source_key=SOURCE_KEY,
                )
            )
        db.commit()
        teacher_email = TEACHERS[0][2]
        print("Demo lecture created.")
        print(f"  teacher:  {teacher_email} / {PASSWORD}")
        print(
            f"  open:     http://localhost:5173/studio/courses/{course.id}/lessons/{lesson.id}/materials/{material.id}/draft"
        )
        print("  then the tab 'Quiz agents'")


if __name__ == "__main__":
    main()
